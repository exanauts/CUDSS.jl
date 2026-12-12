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

## handles

function handle_ctor(ctx)
    context!(ctx) do
        cudssCreate()
    end
end
function handle_dtor(ctx, handle)
    context!(ctx; skip_destroyed=true) do
        cudssDestroy(handle)
    end
end

const idle_handles = HandleCache{CuContext,cudssHandle_t}(handle_ctor, handle_dtor)

function handle()
    cuda = CUDACore.active_state()

    # every task maintains library state per device
    LibraryState = @NamedTuple{handle::cudssHandle_t, stream::CuStream}
    states = get!(task_local_storage(), :CUDSS) do
        Dict{CuContext,LibraryState}()
    end::Dict{CuContext,LibraryState}

    # get library state
    @noinline function new_state(cuda)
        new_handle = pop!(idle_handles, cuda.context)

        finalizer(current_task()) do task
            push!(idle_handles, cuda.context, new_handle)
        end

        cudssSetStream(new_handle, cuda.stream)

        (; handle=new_handle, cuda.stream)
    end
    state = get!(states, cuda.context) do
        new_state(cuda)
    end

    # update stream
    @noinline function update_stream(cuda, state)
        cudssSetStream(state.handle, cuda.stream)
        (; state.handle, cuda.stream)
    end
    if state.stream != cuda.stream
        states[cuda.context] = state = update_stream(cuda, state)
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
