struct CUDSSError <: Exception
    code::cudssStatus_t
end

Base.convert(::Type{cudssStatus_t}, err::CUDSSError) = err.code

Base.showerror(io::IO, err::CUDSSError) =
    print(io, "CUDSSError: ", description(err), " (code $(reinterpret(Int32, err.code)), $(name(err)))")

name(err::CUDSSError) = string(err.code)

function description(err::CUDSSError)
    if err.code == CUDSS_STATUS_SUCCESS
        return "the operation completed successfully"
    elseif err.code == CUDSS_STATUS_NOT_INITIALIZED
        return "the library was not initialized"
    elseif err.code == CUDSS_STATUS_ALLOC_FAILED
        return "the resource allocation failed"
    elseif err.code == CUDSS_STATUS_INVALID_VALUE
        return "an invalid value was used as an argument"
    elseif err.code == CUDSS_STATUS_NOT_SUPPORTED
        return "a parameter is not supported"
    elseif err.code == CUDSS_STATUS_EXECUTION_FAILED
        return "the GPU program failed to execute"
    elseif err.code == CUDSS_STATUS_INTERNAL_ERROR
        return "an internal operation failed"
    else
        return "no description for this error"
    end
end

# outlined functionality to avoid GC frame allocation
@noinline function throw_api_error(res)
    if res == CUDSS_STATUS_ALLOC_FAILED
        throw(OutOfGPUMemoryError())
    else
        throw(CUDSSError(res))
    end
end

# `check` does not retry a failed cuDSS call after reclaiming memory: cuDSS 1.0 rules out running a
# call again on what a failed call left behind.
# - cudssExecute: "After this function returns CUDSS_STATUS_ALLOC_FAILED or
#   CUDSS_STATUS_INTERNAL_ERROR, do not call it again with the same data object."
# - create functions: "If the function writes a non-NULL *data, it must be passed to
#   cudssDataDestroy(), including when this function returns an error." (see `check_create`)
# - destroy functions: "A valid data object is consumed once cleanup begins, including when
#   cleanup reports an error."
# `cudssCreate` (management.jl) and `cudss_execute` (interfaces.jl) reclaim memory on their own terms.
@inline function check(f)
    res = f()
    if res != CUDSS_STATUS_SUCCESS
        throw_api_error(res)
    end
end

# Check the status `res` of a create function that writes its object to `ref`, which must start
# at C_NULL: an object written by a failed call is destroyed with `destroy` before the error is
# thrown.
function check_create(res, ref, destroy)
    if res != CUDSS_STATUS_SUCCESS
        (ref[] == C_NULL) || destroy(ref[])
        throw_api_error(res)
    end
end
