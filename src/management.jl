# cuDSS functions for managing the library

# A handle holds device memory (among it a cuBLAS workspace), which CUDA.jl's pool may be holding: a
# failed creation is tried again after reclaiming memory, at the escalating levels of `retry_reclaim`.
# Every failure is retried, because cuDSS 1.0 reports a lack of device memory here as
# CUDSS_STATUS_NOT_SUPPORTED, not CUDSS_STATUS_ALLOC_FAILED. Each attempt is a new creation: "If the
# function writes a non-NULL *handle, it must be passed to cudssDestroy(), including when this function
# returns an error", so the handle a failed attempt wrote is destroyed first.
function cudssCreate()
    handle = Ref{cudssHandle_t}(C_NULL)
    res = retry_reclaim(!=(CUDSS_STATUS_SUCCESS)) do
        status = unchecked_cudssCreate(handle)
        if status != CUDSS_STATUS_SUCCESS && handle[] != C_NULL
            unchecked_cudssDestroy(handle[])
            handle[] = C_NULL
        end
        status
    end
    (res == CUDSS_STATUS_SUCCESS) || throw_api_error(res)
    handle[]
end

# Not retried: a reclaim frees memory on the active device, and this handle spans several devices.
function cudssCreateMg(device_count, device_indices)
    handle = Ref{cudssHandle_t}(C_NULL)
    res = unchecked_cudssCreateMg(handle, device_count, device_indices)
    check_create(res, handle, unchecked_cudssDestroy)
    handle[]
end

function cudssGetProperty(property::libraryPropertyType)
  value_ref = Ref{Cint}()
  cudssGetProperty(property, value_ref)
  value_ref[]
end

version() = VersionNumber(cudssGetProperty(CUDACore.MAJOR_VERSION),
                          cudssGetProperty(CUDACore.MINOR_VERSION),
                          cudssGetProperty(CUDACore.PATCH_LEVEL))

## threading layer

"""
    path = CUDSS.threading_layer()

Path of the threading layer for GNU OpenMP (`libcudss_mtlayer_gomp`) that ships with the cuDSS library loaded by CUDSS.jl, or `nothing` if there is none.
It is the `libcudss_mtlayer` product of `CUDSS_jll` when it has one, and otherwise the layer next to `libcudss` (for a local installation or `JULIA_CUDSS_LIBRARY_PATH`).
The Windows packages of cuDSS ship a layer for the MSVC OpenMP runtime instead, which is not returned.

See [`CUDSS.set_threading_layer`](@ref).
"""
function threading_layer()
  Sys.islinux() || return nothing
  if CUDSS_INSTALLATION == "YGGDRASIL" && isdefined(CUDSS_jll, :libcudss_mtlayer_path)
    return CUDSS_jll.libcudss_mtlayer_path
  end
  for name in ("libcudss_mtlayer_gomp.so.$(version().major)", "libcudss_mtlayer_gomp.so")
    path = joinpath(dirname(libcudss), name)
    isfile(path) && return path
  end
  return nothing
end

# The threading layer of the library handles that `handle()` returns, "" for none (see `set_threading_layer`)
const THREADING_LAYER = Ref("")

"""
    CUDSS.set_threading_layer(path = CUDSS.threading_layer())
    CUDSS.set_threading_layer(nothing)

Enable the multi-threaded (MT) mode of cuDSS, which runs the host computations of the analysis phase (the reordering and the symbolic factorization) on several CPU threads.
The solvers created afterwards, by any task and on any device, use library handles with the threading layer `path` (see `cudssSetThreadingLayer`), by default the one that ships with cuDSS ([`CUDSS.threading_layer`](@ref)).
`nothing` restores the default single-threaded mode for the solvers created afterwards.
Solvers that already exist keep the mode of their handle.

!!! note
    This setting is global to the Julia process, not to a task or a solver: it also changes the solvers that other packages create afterwards.

The number of threads is cuDSS's default (for the GNU OpenMP layer, the OpenMP default, which `OMP_NUM_THREADS` sets) unless the config parameter `"host_nthreads"` of a solver sets it.
"""
function set_threading_layer(path::Union{AbstractString,Nothing})
  if path === nothing
    THREADING_LAYER[] = ""
  else
    # Load the layer now, so that a wrong path fails here rather than at the next solver. It stays loaded.
    library = Libc.Libdl.dlopen(path)
    Libc.Libdl.dlsym(library, :cudssThreadingInterface)
    THREADING_LAYER[] = String(path)
  end
  return nothing
end

function set_threading_layer()
  path = threading_layer()
  (path === nothing) && error("cuDSS's threading layer was not found next to $(libcudss); pass its path to `CUDSS.set_threading_layer`.")
  set_threading_layer(path)
end

## handles

# Handles are cached per context and threading layer: cuDSS can set a threading layer on a handle, but not remove it.
function handle_ctor((ctx, layer))
    context!(ctx) do
        handle = cudssCreate()
        try
            isempty(layer) || cudssSetThreadingLayer(handle, layer)
        catch
            cudssDestroy(handle)
            rethrow()
        end
        handle
    end
end
function handle_dtor((ctx, layer), handle)
    context!(ctx; skip_destroyed=true) do
        cudssDestroy(handle)
    end
end

const idle_handles = HandleCache{Tuple{CuContext,String},cudssHandle_t}(handle_ctor, handle_dtor)

function handle()
    cuda = CUDACore.active_state()
    key = (cuda.context, THREADING_LAYER[])

    # every task maintains library state per device and threading layer
    LibraryState = @NamedTuple{handle::cudssHandle_t, stream::CuStream}
    states = get!(task_local_storage(), :CUDSS) do
        Dict{Tuple{CuContext,String},LibraryState}()
    end::Dict{Tuple{CuContext,String},LibraryState}

    # get library state
    @noinline function new_state(cuda, key)
        new_handle = pop!(idle_handles, key)

        finalizer(current_task()) do task
            push!(idle_handles, key, new_handle)
        end

        cudssSetStream(new_handle, cuda.stream)

        (; handle=new_handle, cuda.stream)
    end
    state = get!(states, key) do
        new_state(cuda, key)
    end

    # update stream
    @noinline function update_stream(cuda, state)
        cudssSetStream(state.handle, cuda.stream)
        (; state.handle, cuda.stream)
    end
    if state.stream != cuda.stream
        states[key] = state = update_stream(cuda, state)
    end

    return state.handle
end

# Create a batch of pointers in device memory from a batch of dense vectors or matrices
@inline function unsafe_cudss_batch(batch::Vector{<:CuArray{T}}) where T <: BlasFloat
    cuPtrs = Base.unsafe_convert.(CuPtr{Cvoid}, batch) |> CuVector
    return cuPtrs
end

# Create a batch of pointers in device memory from a batch of sparse matrices
@inline function unsafe_cudss_batch(batch::Vector{CuSparseMatrixCSR{T,INT}}) where {T <: BlasFloat, INT <: CudssInt}
    rowPtrs = [Base.unsafe_convert(CuPtr{Cvoid}, Aᵢ.rowPtr) for Aᵢ in batch] |> CuVector
    colVals = [Base.unsafe_convert(CuPtr{Cvoid}, Aᵢ.colVal) for Aᵢ in batch] |> CuVector
    nzVals = [Base.unsafe_convert(CuPtr{Cvoid}, Aᵢ.nzVal) for Aᵢ in batch] |> CuVector
    return rowPtrs, colVals, nzVals
end
