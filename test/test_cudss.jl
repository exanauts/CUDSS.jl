function cudss_version()
  @test CUDSS.version() >= v"1.0.0"
end

function cudss_dense()
  n = 20
  p = 4
  @testset "cudss_update -- precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "CuVector" begin
      A_cpu = rand(T, n)
      A_gpu = CuVector(A_cpu)
      matrix = CudssMatrix(A_gpu)
      format = Ref{Cint}()
      CUDSS.cudssMatrixGetFormat(matrix, format)
      @test format[] == CUDSS.CUDSS_MFORMAT_DENSE |> Cint

      A_cpu2 = rand(T, n)
      A_gpu2 = CuVector(A_cpu2)
      cudss_update(matrix, A_gpu2)
    end

    @testset "CuMatrix" begin
      A_cpu = rand(T, n, p)
      A_gpu = CuMatrix(A_cpu)
      matrix = CudssMatrix(A_gpu)
      format = Ref{Cint}()
      CUDSS.cudssMatrixGetFormat(matrix, format)
      @test format[] == CUDSS.CUDSS_MFORMAT_DENSE |> Cint

      A_cpu2 = rand(T, n, p)
      A_gpu2 = CuMatrix(A_cpu2)
      cudss_update(matrix, A_gpu2)
    end
  end
end

function cudss_sparse()
  n = 20
  @testset "cudss_update -- precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      A_cpu = sprand(T, n, n, 1.0)
      A_cpu = A_cpu + A_cpu'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
      @testset "view = $view" for view in ('L', 'U', 'F')
        @testset "structure = $structure" for structure in ("G", "S", "H", "SPD", "HPD")
          matrix = CudssMatrix(A_gpu, structure, view)
          format = Ref{Cint}()
          CUDSS.cudssMatrixGetFormat(matrix, format)
          @test format[] == CUDSS.CUDSS_MFORMAT_CSR |> Cint

          A_cpu2 = sprand(T, n, n, 1.0)
          A_cpu2 = A_cpu2 + A_cpu2'
          A_gpu2 = CuSparseMatrixCSR{T,INT}(A_cpu2)
          cudss_update(matrix, A_gpu2)
        end
      end
    end
  end
end

function cudss_solver()
  n = 20
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      A_cpu = sprand(T, n, n, 1.0)
      A_cpu = A_cpu * A_cpu' + I
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
      @testset "structure = $structure" for structure in ("G", "S", "H", "SPD", "HPD")
        @testset "view = $view" for view in ('L', 'U', 'F')
          solver = CudssSolver(A_gpu, structure, view)
          cudss_set(solver, "matching_alg", "algo6")  # matching (AUTO, the default) for "perm_matching" / "scale_row" / "scale_col"

          x_cpu = zeros(T, n)
          x_gpu = CuVector(x_cpu)
          b_cpu = rand(T, n)
          b_gpu = CuVector(b_cpu)
          cudss("analysis", solver, x_gpu, b_gpu)
          cudss("factorization", solver, x_gpu, b_gpu)

          memory_estimates = Vector{Int64}(undef, 16)
          buffer_int = Vector{INT}(undef, n)
          buffer_R = Vector{R}(undef, n)
          buffer_T = Vector{T}(undef, n)

          cudss_solver_data_parameters(solver, structure, n, memory_estimates, buffer_int, buffer_R, buffer_T)
          cudss_solver_config_parameters(solver)
        end
      end
    end
  end
end

# Split out of cudss_solver: one large function with deeply nested @testset loops
# takes tens of minutes to compile on Julia 1.13 (LLVM LICM/MemorySSA).
function cudss_solver_data_parameters(solver, structure, n, memory_estimates, buffer_int::Vector{INT}, buffer_R, buffer_T) where INT
  @testset "data parameter = $parameter" for parameter in CUDSS_DATA_PARAMETERS
    parameter ∈ ("comm_device", "comm_host", "user_schur_indices", "schur_shape", "schur_matrix", "user_nd_partition_tree", "nd_partition_tree", "user_host_interrupt") && continue
    @testset "cudss_set" begin
      (parameter == "nsuperpanels") && continue
      if parameter == "user_perm"
        perm_cpu = INT[i for i=n:-1:1]
        cudss_set(solver, parameter, perm_cpu)
        perm_gpu = CuVector{INT}(perm_cpu)
        cudss_set(solver, parameter, perm_gpu)
      end
      if parameter ∈ ("perm_row", "perm_col", "perm_reorder_row", "perm_reorder_col", "perm_matching")
        cudss_set(solver, parameter, buffer_int)
      end
      if parameter ∈ ("scale_row", "scale_col")
        cudss_set(solver, parameter, buffer_R)
      end
      (parameter == "diag") && cudss_set(solver, parameter, buffer_T)
      (parameter == "memory_estimates") && cudss_set(solver, parameter, memory_estimates)
      (parameter == "info") && cudss_set(solver, parameter, 1)
    end
    @testset "cudss_get" begin
      parameter ∈ ("comm_device", "comm_host", "user_perm", "perm_row", "perm_col", "ubatch_mask") && continue
      (parameter == "inertia") && !(structure ∈ ("S", "H")) && continue
      # The automatic matching ("algo6") disables matching for SPD / HPD matrices since cuDSS 1.0.
      (parameter ∈ ("perm_matching", "scale_row", "scale_col")) && (structure ∈ ("SPD", "HPD")) && continue
      val = cudss_get(solver, parameter)
      (parameter == "flops") && @test val isa Int64 && val > 0
      (parameter == "ir_n_steps_performed") && @test val == 0
    end
  end
end

function cudss_solver_config_parameters(solver)
  @testset "config parameter = $parameter" for parameter in CUDSS_CONFIG_PARAMETERS
    parameter ∈ ("device_indices", "nd_nlevels", "ubatch_size", "ubatch_index") && continue
    @testset "cudss_get" begin
      if parameter != "host_nthreads"
        val = cudss_get(solver, parameter)
      end
    end
    @testset "cudss_set" begin
      (parameter == "device_count") && cudss_set(solver, parameter, 1)
      (parameter == "ir_n_steps") && cudss_set(solver, parameter, 1)
      (parameter == "ir_tol") && cudss_set(solver, parameter, 1e-8)
      (parameter == "pivot_threshold") && cudss_set(solver, parameter, 2.0)
      (parameter == "pivot_epsilon") && cudss_set(solver, parameter, 1e-12)
      (parameter == "max_lu_nnz") && cudss_set(solver, parameter, 10)
      (parameter == "hybrid_device_memory_limit") && cudss_set(solver, parameter, 2048)
      (parameter == "host_nthreads") && cudss_set(solver, parameter, 0)
      for algo in ("default", "none", "algo1", "algo2", "algo3", "algo4", "algo5")
        (parameter == "matching_alg") && cudss_set(solver, parameter, algo)
        (parameter == "reordering_alg") && cudss_set(solver, parameter, algo)
        (parameter == "factorization_alg") && cudss_set(solver, parameter, algo)
        (parameter == "solve_alg") && cudss_set(solver, parameter, algo)
        (parameter == "pivot_epsilon_alg") && cudss_set(solver, parameter, algo)
      end
      for flag in (0, 1)
        (parameter == "schur_mode") && cudss_set(solver, parameter, flag)
        (parameter == "deterministic_mode") && cudss_set(solver, parameter, flag)
        (parameter == "hybrid_memory_mode") && cudss_set(solver, parameter, flag)
        (parameter == "hybrid_execute_mode") && cudss_set(solver, parameter, flag)
        (parameter == "use_superpanels") && cudss_set(solver, parameter, flag)
        (parameter == "use_cuda_register_memory") && cudss_set(solver, parameter, flag)
      end
      for pivoting in ('C', 'R', 'N', 'A', 'D', 'L', 'B')
        (parameter == "pivot_type") && cudss_set(solver, parameter, pivoting)
        (parameter == "pivot_type") && @test cudss_get(solver, parameter) == convert(CUDSS.cudssPivotType_t, pivoting)
      end
      for mode in ('N', 'T', 'C', 0)
        (parameter == "solve_mode") && cudss_set(solver, parameter, mode)
        (parameter == "solve_mode") && @test cudss_get(solver, parameter) == convert(CUDSS.cudssSolveMode_t, mode)
      end
      for mode in ("keep_block_diagonal", "keep_strict_diagonal", "disabled", 0)
        (parameter == "downcast_factors") && cudss_set(solver, parameter, mode)
        (parameter == "downcast_factors") && @test cudss_get(solver, parameter) == convert(CUDSS.cudssDowncastFactorsMode_t, mode)
      end
      for flag in (1, 0)
        (parameter == "memory_optimization_setting") && cudss_set(solver, parameter, flag)
        (parameter == "force_nonsymmetric_matching") && cudss_set(solver, parameter, flag)
        (parameter ∈ ("memory_optimization_setting", "force_nonsymmetric_matching")) && @test cudss_get(solver, parameter) == flag
      end
      (parameter == "emulation_mantissa_bit_count") && cudss_set(solver, parameter, cudss_get(solver, parameter))
    end
  end
end

function cudss_inertia_matching()
  # cuDSS 0.8 reported (0, 0) as inertia once matching was enabled. cuDSS 1.0 reports the
  # correct inertia with every matching algorithm, including the new default (AUTO).
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    INT = Cint
    n = 60
    A_cpu = sprand(T, n, n, 0.05)
    A_cpu = A_cpu + A_cpu' + Diagonal(2 * randn(real(T), n))
    λ = eigvals(Hermitian(Matrix(A_cpu)))
    expected = (INT(count(>(0), λ)), INT(count(<(0), λ)))
    A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    x_gpu = CuVector(zeros(T, n))
    b_gpu = CuVector(rand(T, n))
    structure = T <: Real ? "S" : "H"
    @testset "matching_alg = $algo" for algo in ("auto", "none", "algo1", "algo2", "algo3", "algo4", "algo5")
      solver = CudssSolver(A_gpu, structure, 'F')
      (algo != "auto") && cudss_set(solver, "matching_alg", algo)
      cudss("analysis", solver, x_gpu, b_gpu)
      cudss("factorization", solver, x_gpu, b_gpu)
      @test cudss_get(solver, "inertia") == expected
    end
  end
end

function cudss_execution()
  n = 100
  p = 5
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      @testset "Unsymmetric -- Non-Hermitian" begin
        @testset "Pivoting = $pivot" for pivot in ('C', 'R', 'N', 'L')
          A_cpu = sprand(T, n, n, 0.02) + I
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)

          A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
          x_gpu = CuVector(x_cpu)
          b_gpu = CuVector(b_cpu)

          matrix = CudssMatrix(A_gpu, "G", 'F')
          config = CudssConfig()
          data = CudssData()
          solver = CudssSolver(matrix, config, data)
          cudss_set(solver, "pivot_type", pivot)
          # GLOBAL_COL / GLOBAL_ROW pivoting requires a COLAMD-family reordering
          (pivot in ('C', 'R')) && cudss_set(solver, "reordering_alg", "algo2")
          # LOCAL_BLOCK pivoting requires the AMD or nested dissection reordering
          (pivot == 'L') && cudss_set(solver, "reordering_alg", "algo3")

          cudss("analysis", solver, x_gpu, b_gpu)
          cudss("factorization", solver, x_gpu, b_gpu)
          cudss("solve", solver, x_gpu, b_gpu)

          r_gpu = b_gpu - A_gpu * x_gpu
          @test norm(r_gpu) ≤ √eps(R)

          # In-place LU
          d_gpu = rand(T, n) |> CuVector
          A_gpu = A_gpu + Diagonal(d_gpu)
          cudss_update(solver, A_gpu)

          c_cpu = rand(T, n)
          c_gpu = CuVector(c_cpu)

          cudss("refactorization", solver, x_gpu, c_gpu)
          cudss("solve", solver, x_gpu, c_gpu)

          r_gpu = c_gpu - A_gpu * x_gpu
          @test norm(r_gpu) ≤ √eps(R)
        end
      end

      # Real symmetric matrices use "S" (LDLᵀ). Complex matrices are tested both as complex
      # symmetric ("S", Aᵀ = A, LDLᵀ) and as Hermitian ("H", Aᴴ = A, LDLᴴ): the two structures
      # complete a triangular view differently.
      @testset "Symmetric -- Hermitian" begin
        @testset "structure = $structure" for structure in (T <: Real ? ("S",) : ("S", "H"))
          @testset "view = $view" for view in ('F', 'L', 'U')
            @testset "Pivoting = $pivot" for pivot in ('C', 'R', 'N', 'D', 'B')
              A_cpu = sprand(T, n, n, 0.01) + I
              A_cpu = (structure == "S") ? A_cpu + transpose(A_cpu) : A_cpu + A_cpu'
              X_cpu = zeros(T, n, p)
              B_cpu = rand(T, n, p)

              (view == 'L') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril))
              (view == 'U') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu))
              (view == 'F') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu))
              X_gpu = CuMatrix(X_cpu)
              B_gpu = CuMatrix(B_cpu)

              matrix = CudssMatrix(A_gpu, structure, view)
              config = CudssConfig()
              data = CudssData()
              solver = CudssSolver(matrix, config, data)
              cudss_set(solver, "pivot_type", pivot)
              # GLOBAL_COL / GLOBAL_ROW pivoting requires a COLAMD-family reordering
              (pivot in ('C', 'R')) && cudss_set(solver, "reordering_alg", "algo2")
              # DIAGONAL / BUNCH_KAUFMAN pivoting requires the AMD or nested dissection reordering
              (pivot in ('D', 'B')) && cudss_set(solver, "reordering_alg", "algo3")

              cudss("analysis", solver, X_gpu, B_gpu)
              cudss("factorization", solver, X_gpu, B_gpu)
              cudss("solve", solver, X_gpu, B_gpu)

              R_gpu = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * X_gpu
              @test norm(R_gpu) ≤ √eps(R)

              # In-place LDLᵀ / LDLᴴ
              d_gpu = rand(R, n) |> CuVector
              A_gpu = A_gpu + Diagonal(d_gpu)
              cudss_update(solver, A_gpu)

              C_cpu = rand(T, n, p)
              C_gpu = CuMatrix(C_cpu)

              cudss("refactorization", solver, X_gpu, C_gpu)
              cudss("solve", solver, X_gpu, C_gpu)

              R_gpu = C_gpu - ( CuSparseMatrixCSR{T,INT}(A_cpu) + Diagonal(d_gpu) ) * X_gpu
              @test norm(R_gpu) ≤ √eps(R)
            end
          end
        end
      end

      @testset "SPD -- HPD" begin
        @testset "view = $view" for view in ('F', 'L', 'U')
          @testset "Pivoting = $pivot" for pivot in ('C', 'R', 'N')
            A_cpu = sprand(T, n, n, 0.01)
            A_cpu = A_cpu * A_cpu' + I
            X_cpu = zeros(T, n, p)
            B_cpu = rand(T, n, p)

            (view == 'L') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril))
            (view == 'U') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu))
            (view == 'F') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu))
            X_gpu = CuMatrix(X_cpu)
            B_gpu = CuMatrix(B_cpu)

            structure = T <: Real ? "SPD" : "HPD"
            matrix = CudssMatrix(A_gpu, structure, view)
            config = CudssConfig()
            data = CudssData()
            solver = CudssSolver(matrix, config, data)
            cudss_set(solver, "pivot_type", pivot)
            # GLOBAL_COL / GLOBAL_ROW pivoting requires a COLAMD-family reordering
            (pivot in ('C', 'R')) && cudss_set(solver, "reordering_alg", "algo2")

            cudss("analysis", solver, X_gpu, B_gpu)
            cudss("factorization", solver, X_gpu, B_gpu)
            cudss("solve", solver, X_gpu, B_gpu)

            R_gpu = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * X_gpu
            @test norm(R_gpu) ≤ √eps(R)

            # In-place LLᵀ / LLᴴ
            d_gpu = rand(R, n) |> CuVector
            A_gpu = A_gpu + Diagonal(d_gpu)
            cudss_update(solver, A_gpu)

            C_cpu = rand(T, n, p)
            C_gpu = CuMatrix(C_cpu)

            cudss("refactorization", solver, X_gpu, C_gpu)
            cudss("solve", solver, X_gpu, C_gpu)

            R_gpu = C_gpu - ( CuSparseMatrixCSR{T,INT}(A_cpu) + Diagonal(d_gpu) ) * X_gpu
            @test norm(R_gpu) ≤ √eps(R)
          end
        end
      end

      # cuDSS (0.8 and 1.0) returns wrong results, with "info" == 0, for the LLᵀ factorization
      # of a complex symmetric matrix ("SPD" with a complex type): the error grows with the
      # imaginary part of the matrix. Use "S" (LDLᵀ) for complex symmetric matrices and "HPD"
      # for Hermitian positive-definite ones. The test is marked broken so that a cuDSS
      # release fixing it is noticed.
      if T <: Complex
        @testset "Complex symmetric -- LLᵀ" begin
          M_cpu = sprand(R, n, n, 0.02)
          N_cpu = sprand(R, n, n, 0.02)
          # Diagonally dominant complex symmetric matrix: the LLᵀ pivots have a positive real part
          A_cpu = T.((M_cpu + transpose(M_cpu) + 20I) + 0.5im * (N_cpu + transpose(N_cpu)))
          X_cpu = zeros(T, n, p)
          B_cpu = rand(T, n, p)

          A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
          X_gpu = CuMatrix(X_cpu)
          B_gpu = CuMatrix(B_cpu)

          solver = CudssSolver(A_gpu, "SPD", 'F')
          cudss("analysis", solver, X_gpu, B_gpu)
          cudss("factorization", solver, X_gpu, B_gpu)
          cudss("solve", solver, X_gpu, B_gpu)

          @test cudss_get(solver, "info") == 0
          R_gpu = B_gpu - A_gpu * X_gpu
          @test_broken norm(R_gpu) ≤ √eps(R)
        end
      end
    end
  end
end

function cudss_solve_mode()
  n = 100
  p = 3
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    R = real(T)
    INT = Cint
    @testset "structure = $structure" for structure in ("G", "S")
      A_cpu = sprand(T, n, n, 0.02) + I
      (structure == "S") && (A_cpu = A_cpu + transpose(A_cpu))
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
      X_gpu = CuMatrix(zeros(T, n, p))
      B_cpu = rand(T, n, p)
      B_gpu = CuMatrix(B_cpu)

      solver = CudssSolver(A_gpu, structure, 'F')
      cudss("analysis", solver, X_gpu, B_gpu)
      cudss("factorization", solver, X_gpu, B_gpu)
      # Conjugate-transpose solves are only supported for complex general matrices.
      modes = (T <: Complex && structure == "G") ? ('N', 'T', 'C') : ('N', 'T')
      @testset "solve_mode = $mode" for mode in modes
        op = mode == 'N' ? identity : mode == 'T' ? transpose : adjoint
        cudss_set(solver, "solve_mode", mode)
        cudss("solve", solver, X_gpu, B_gpu)
        @test norm(B_cpu - op(A_cpu) * Array(X_gpu)) ≤ √eps(R) * norm(B_cpu)
      end
    end

    @testset "generic API" begin
      A_cpu = sprand(T, n, n, 0.02) + I
      b_cpu = rand(T, n)
      solver = lu(CuSparseMatrixCSR{T,INT}(A_cpu))
      cudss_set(solver, "solve_mode", 'T')
      x_gpu = solver \ CuVector(b_cpu)
      @test norm(b_cpu - transpose(A_cpu) * Array(x_gpu)) ≤ √eps(R) * norm(b_cpu)
    end
  end
end

function cudss_bunch_kaufman()
  n = 80
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    R = real(T)
    INT = Cint
    # Symmetric / Hermitian indefinite matrix
    A_cpu = sprand(T, n, n, 0.05)
    A_cpu = A_cpu + A_cpu' + Diagonal(2 * randn(R, n))
    λ = eigvals(Hermitian(Matrix(A_cpu)))
    A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    x_gpu = CuVector(zeros(T, n))
    b_cpu = rand(T, n)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "S" : "H"
    solver = CudssSolver(A_gpu, structure, 'F')
    cudss_set(solver, "pivot_type", 'B')
    cudss_set(solver, "reordering_alg", "algo3")
    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)
    @test norm(b_cpu - A_cpu * Array(x_gpu)) ≤ √eps(R) * norm(b_cpu)
    @test cudss_get(solver, "pivot_type") == CUDSS.CUDSS_PIVOT_BUNCH_KAUFMAN
    @test cudss_get(solver, "inertia") == (INT(count(>(0), λ)), INT(count(<(0), λ)))

    # Refactorization with a shifted diagonal
    d_cpu = 2 * randn(R, n)
    B_cpu = A_cpu + Diagonal(d_cpu)
    cudss_update(solver, CuSparseMatrixCSR{T,INT}(B_cpu))
    cudss("refactorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)
    @test norm(b_cpu - B_cpu * Array(x_gpu)) ≤ √eps(R) * norm(b_cpu)
  end
end

function cudss_generic()
  n = 100
  p = 5
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      @testset "Unsymmetric -- Non-Hermitian" begin
        A_cpu = sprand(T, n, n, 0.02) + I
        b_cpu = rand(T, n)
        x_cpu = zeros(T, n)

        A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
        b_gpu = CuVector(b_cpu)

        @testset "lu!" begin
          solver = CudssSolver(A_gpu, "G", 'F')
          x_gpu = CuVector(x_cpu)
          cudss("analysis", solver, x_gpu, b_gpu)
          solver = lu!(solver, A_gpu)
          @test !solver.fresh_factorization
        end

        @testset "ldiv!" begin
          solver = lu(A_gpu)
          x_gpu = CuVector(x_cpu)
          ldiv!(x_gpu, solver, b_gpu)
          r_gpu = b_gpu - A_gpu * x_gpu
          @test norm(r_gpu) ≤ √eps(R)

          A_gpu2 = rand(T) * A_gpu
          lu!(solver, A_gpu2)
          x_gpu .= b_gpu
          ldiv!(solver, x_gpu)
          r_gpu2 = b_gpu - A_gpu2 * x_gpu
          @test norm(r_gpu2) ≤ √eps(R)

          A_gpu3 = rand(T) * A_gpu
          lu!(solver, A_gpu3)
          x_gpu .= b_gpu
          cudss_x_gpu = CudssMatrix(x_gpu)
          ldiv!(solver, cudss_x_gpu)
          r_gpu3 = b_gpu - A_gpu3 * x_gpu
          @test norm(r_gpu3) ≤ √eps(R)

          A_gpu4 = rand(T) * A_gpu
          lu!(solver, A_gpu4)
          cudss_x_gpu = CudssMatrix(x_gpu)
          cudss_b_gpu = CudssMatrix(b_gpu)
          ldiv!(cudss_x_gpu, solver, cudss_b_gpu)
          r_gpu4 = b_gpu - A_gpu4 * x_gpu
          @test norm(r_gpu4) ≤ √eps(R)
        end

        @testset "\\" begin
          solver = lu(A_gpu)
          x_gpu = solver \ b_gpu
          r_gpu = b_gpu - A_gpu * x_gpu
          @test norm(r_gpu) ≤ √eps(R)

          A_gpu2 = rand(T) * A_gpu
          lu!(solver, A_gpu2)
          x_gpu = solver \ b_gpu
          r_gpu2 = b_gpu - A_gpu2 * x_gpu
          @test norm(r_gpu2) ≤ √eps(R)
        end
      end

      @testset "Symmetric -- Hermitian" begin
        @testset "view = $view" for view in ('F', 'L', 'U')
          A_cpu = sprand(T, n, n, 0.01) + I
          A_cpu = A_cpu + A_cpu'
          B_cpu = rand(T, n, p)
          X_cpu = rand(T, n, p)

          (view == 'L') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril))
          (view == 'U') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu))
          (view == 'F') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu))
          B_gpu = CuMatrix(B_cpu)

          @testset "ldlt!" begin
            structure = T <: Real ? "S" : "H"
            solver = CudssSolver(A_gpu, structure, view)
            X_gpu = CuMatrix(X_cpu)
            cudss("analysis", solver, X_gpu, B_gpu)
            solver = ldlt!(solver, A_gpu)
            @test !solver.fresh_factorization
          end

          @testset "ldiv!" begin
            solver = ldlt(A_gpu; view)
            X_gpu = CuMatrix(X_cpu)
            ldiv!(X_gpu, solver, B_gpu)
            R_gpu = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * X_gpu
            @test norm(R_gpu) ≤ √eps(R)

            c = rand(R)
            A_cpu2 = c * A_cpu
            A_gpu2 = c * A_gpu
            ldlt!(solver, A_gpu2)
            X_gpu .= B_gpu
            ldiv!(solver, X_gpu)
            R_gpu2 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu2) * X_gpu
            @test norm(R_gpu2) ≤ √eps(R)

            c = rand(R)
            A_cpu3 = c * A_cpu
            A_gpu3 = c * A_gpu
            ldlt!(solver, A_gpu3)
            X_gpu .= B_gpu
            cudss_X_gpu = CudssMatrix(X_gpu)
            ldiv!(solver, cudss_X_gpu)
            R_gpu3 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu3) * X_gpu
            @test norm(R_gpu3) ≤ √eps(R)

            c = rand(R)
            A_cpu4 = c * A_cpu
            A_gpu4 = c * A_gpu
            ldlt!(solver, A_gpu4)
            cudss_X_gpu = CudssMatrix(X_gpu)
            cudss_B_gpu = CudssMatrix(B_gpu)
            ldiv!(cudss_X_gpu, solver, cudss_B_gpu)
            R_gpu4 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu4) * X_gpu
            @test norm(R_gpu4) ≤ √eps(R)
          end

          @testset "\\" begin
            solver = ldlt(A_gpu; view)
            X_gpu = solver \ B_gpu
            R_gpu = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * X_gpu
            @test norm(R_gpu) ≤ √eps(R)

            c = rand(R)
            A_cpu2 = c * A_cpu
            A_gpu2 = c * A_gpu

            ldlt!(solver, A_gpu2)
            X_gpu = solver \ B_gpu
            R_gpu2 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu2) * X_gpu
            @test norm(R_gpu2) ≤ √eps(R)
          end
        end
      end

      # `Symmetric` dispatches to the (complex) symmetric LDLᵀ, `Hermitian` to the LDLᴴ. They only
      # differ for complex matrices, where the two wrappers complete the triangle differently.
      @testset "Symmetric / Hermitian wrappers" begin
        @testset "uplo = $uplo" for uplo in (:L, :U)
          B_cpu = rand(T, n, p)
          X_gpu = CuMatrix(zeros(T, n, p))
          B_gpu = CuMatrix(B_cpu)
          A_cpu = sprand(T, n, n, 0.01) + I
          tri = uplo == :L ? tril : triu

          S_cpu = A_cpu + transpose(A_cpu)
          solver = ldlt(Symmetric(CuSparseMatrixCSR{T,INT}(tri(S_cpu)), uplo))
          @test cudss_get(solver, "inertia") isa Tuple
          ldiv!(X_gpu, solver, B_gpu)
          @test norm(B_gpu - CuSparseMatrixCSR{T,INT}(S_cpu) * X_gpu) ≤ √eps(R)

          H_cpu = A_cpu + A_cpu'
          solver = ldlt(Hermitian(CuSparseMatrixCSR{T,INT}(tri(H_cpu)), uplo))
          ldiv!(X_gpu, solver, B_gpu)
          @test norm(B_gpu - CuSparseMatrixCSR{T,INT}(H_cpu) * X_gpu) ≤ √eps(R)
        end
      end

      @testset "SPD -- HPD" begin
        @testset "view = $view" for view in ('F', 'L', 'U')
          A_cpu = sprand(T, n, n, 0.01)
          A_cpu = A_cpu * A_cpu' + I
          B_cpu = rand(T, n, p)
          X_cpu = zeros(T, n, p)

          (view == 'L') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril))
          (view == 'U') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu))
          (view == 'F') && (A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu))
          B_gpu = CuMatrix(B_cpu)

          @testset "cholesky!" begin
            structure = T <: Real ? "SPD" : "HPD"
            solver = CudssSolver(A_gpu, structure, view)
            X_gpu = CuMatrix(X_cpu)
            cudss("analysis", solver, X_gpu, B_gpu)
            solver = cholesky!(solver, A_gpu)
            @test !solver.fresh_factorization
          end

          @testset "ldiv!" begin
            solver = cholesky(A_gpu; view)
            X_gpu = CuMatrix(X_cpu)
            ldiv!(X_gpu, solver, B_gpu)
            R_gpu = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * X_gpu
            @test norm(R_gpu) ≤ √eps(R)

            c = rand(R)
            A_cpu2 = c * A_cpu
            A_gpu2 = c * A_gpu
            cholesky!(solver, A_gpu2)
            X_gpu .= B_gpu
            ldiv!(solver, X_gpu)
            R_gpu2 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu2) * X_gpu
            @test norm(R_gpu2) ≤ √eps(R)

            c = rand(R)
            A_cpu3 = c * A_cpu
            A_gpu3 = c * A_gpu
            cholesky!(solver, A_gpu3)
            X_gpu .= B_gpu
            cudss_X_gpu = CudssMatrix(X_gpu)
            ldiv!(solver, cudss_X_gpu)
            R_gpu3 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu3) * X_gpu
            @test norm(R_gpu3) ≤ √eps(R)

            c = rand(R)
            A_cpu4 = c * A_cpu
            A_gpu4 = c * A_gpu
            cholesky!(solver, A_gpu4)
            cudss_X_gpu = CudssMatrix(X_gpu)
            cudss_B_gpu = CudssMatrix(B_gpu)
            ldiv!(cudss_X_gpu, solver, cudss_B_gpu)
            R_gpu4 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu4) * X_gpu
            @test norm(R_gpu4) ≤ √eps(R)
          end

          @testset "\\" begin
            solver = cholesky(A_gpu; view)
            X_gpu = solver \ B_gpu
            R_gpu = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * X_gpu
            @test norm(R_gpu) ≤ √eps(R)

            c = rand(R)
            A_cpu2 = c * A_cpu
            A_gpu2 = c * A_gpu

            cholesky!(solver, A_gpu2)
            X_gpu = solver \ B_gpu
            R_gpu2 = B_gpu - CuSparseMatrixCSR{T,INT}(A_cpu2) * X_gpu
            @test norm(R_gpu2) ≤ √eps(R)
          end
        end
      end
    end
  end
end

function user_permutation()
  function permutation_lu(T, INT, A_cpu, x_cpu, b_cpu, permutation)
    A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    solver = CudssSolver(A_gpu, "G", 'F')

    cudss_set(solver, "user_perm", permutation)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    nz = cudss_get(solver, "lu_nnz")
    return nz
  end

  function permutation_ldlt(T, INT, A_cpu, x_cpu, b_cpu, permutation, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "S" : "H"
    solver = CudssSolver(A_gpu, structure, uplo)
    cudss_set(solver, "user_perm", permutation)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    nz = cudss_get(solver, "lu_nnz")
    return nz
  end

  function permutation_llt(T, INT, A_cpu, x_cpu, b_cpu, permutation, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "SPD" : "HPD"
    solver = CudssSolver(A_gpu, structure, uplo)
    cudss_set(solver, "user_perm", permutation)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    nz = cudss_get(solver, "lu_nnz")
    return nz
  end

  @testset "integer = $INT" for INT in (Cint,) # Int64)
    n = 1000
    perm1_cpu = Vector{INT}(undef, n)
    perm2_cpu = Vector{INT}(undef, n)
    for i = 1:n
      perm1_cpu[i] = i
      perm2_cpu[i] = n-i+1
    end
    perm1_gpu = CuVector{INT}(perm1_cpu)
    perm2_gpu = CuVector{INT}(perm2_cpu)

    @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
      @testset "LU" begin
        A_cpu = sprand(T, n, n, 0.05) + I
        x_cpu = zeros(T, n)
        b_cpu = rand(T, n)
        nz1_cpu = permutation_lu(T, INT, A_cpu, x_cpu, b_cpu, perm1_cpu)
        nz2_cpu = permutation_lu(T, INT, A_cpu, x_cpu, b_cpu, perm2_cpu)
        nz1_gpu = permutation_lu(T, INT, A_cpu, x_cpu, b_cpu, perm1_gpu)
        nz2_gpu = permutation_lu(T, INT, A_cpu, x_cpu, b_cpu, perm2_gpu)
        @test nz1_cpu == nz1_gpu
        @test nz2_cpu == nz2_gpu
        @test nz1_cpu != nz2_cpu
      end
      @testset "LDLᵀ / LDLᴴ" begin
        A_cpu = sprand(T, n, n, 0.05) + I
        A_cpu = A_cpu + A_cpu'
        x_cpu = zeros(T, n)
        b_cpu = rand(T, n)
        @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
          nz1_cpu = permutation_ldlt(T, INT, A_cpu, x_cpu, b_cpu, perm1_cpu, uplo)
          nz2_cpu = permutation_ldlt(T, INT, A_cpu, x_cpu, b_cpu, perm2_cpu, uplo)
          nz1_gpu = permutation_ldlt(T, INT, A_cpu, x_cpu, b_cpu, perm1_gpu, uplo)
          nz2_gpu = permutation_ldlt(T, INT, A_cpu, x_cpu, b_cpu, perm2_gpu, uplo)
          @test nz1_cpu == nz1_gpu
          @test nz2_cpu == nz2_gpu
          @test nz1_cpu != nz2_cpu
        end
      end
      @testset "LLᵀ / LLᴴ" begin
        A_cpu = sprand(T, n, n, 0.01)
        A_cpu = A_cpu * A_cpu' + I
        x_cpu = zeros(T, n)
        b_cpu = rand(T, n)
        @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
          nz1_cpu = permutation_llt(T, INT, A_cpu, x_cpu, b_cpu, perm1_cpu, uplo)
          nz2_cpu = permutation_llt(T, INT, A_cpu, x_cpu, b_cpu, perm2_cpu, uplo)
          nz1_gpu = permutation_llt(T, INT, A_cpu, x_cpu, b_cpu, perm1_gpu, uplo)
          nz2_gpu = permutation_llt(T, INT, A_cpu, x_cpu, b_cpu, perm2_gpu, uplo)
          @test nz1_cpu == nz1_gpu
          @test nz2_cpu == nz2_gpu
          @test nz1_cpu != nz2_cpu
        end
      end
    end
  end
end

function iterative_refinement()
  function ir_lu(T, INT, A_cpu, x_cpu, b_cpu, ir)
    A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    solver = CudssSolver(A_gpu, "G", 'F')
    cudss_set(solver, "ir_n_steps", ir)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)
    @test cudss_get(solver, "ir_n_steps_performed") == ir

    r_gpu = b_gpu - A_gpu * x_gpu
    return norm(r_gpu)
  end

  function ir_ldlt(T, INT, A_cpu, x_cpu, b_cpu, ir, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "S" : "H"
    solver = CudssSolver(A_gpu, structure, uplo)
    cudss_set(solver, "ir_n_steps", ir)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * x_gpu
    return norm(r_gpu)
  end

  function ir_llt(T, INT, A_cpu, x_cpu, b_cpu, ir, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "SPD" : "HPD"
    solver = CudssSolver(A_gpu, structure, uplo)
    cudss_set(solver, "ir_n_steps", ir)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * x_gpu
    return norm(r_gpu)
  end

  n = 100
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      @testset "number of iterative refinement: $ir" for ir in (1, 2)
        @testset "LU" begin
          A_cpu = sprand(T, n, n, 0.05) + I
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)
          res = ir_lu(T, INT, A_cpu, x_cpu, b_cpu, ir)
          @test res ≤ √eps(R)
        end
        @testset "LDLᵀ / LDLᴴ" begin
          A_cpu = sprand(T, n, n, 0.05) + I
          A_cpu = A_cpu + A_cpu'
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)
          @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
            res = ir_ldlt(T, INT, A_cpu, x_cpu, b_cpu, ir, uplo)
            @test res ≤ √eps(R)
          end
        end
        @testset "LLᵀ / LLᴴ" begin
          A_cpu = sprand(T, n, n, 0.01)
          A_cpu = A_cpu * A_cpu' + I
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)
          @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
            res = ir_llt(T, INT, A_cpu, x_cpu, b_cpu, ir, uplo)
            @test res ≤ √eps(R)
          end
        end
      end
    end
  end
end

function small_matrices()
  function cudss_lu(T, INT, A_cpu, x_cpu, b_cpu)
    A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    solver = CudssSolver(A_gpu, "G", 'F')

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - A_gpu * x_gpu
    return norm(r_gpu)
  end

  function cudss_ldlt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "S" : "H"
    solver = CudssSolver(A_gpu, structure, uplo)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * x_gpu
    return norm(r_gpu)
  end

  function cudss_llt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "SPD" : "HPD"
    solver = CudssSolver(A_gpu, structure, uplo)

    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * x_gpu
    return norm(r_gpu)
  end

  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      @testset "Size of the linear system: $n" for n in 1:16
        @testset "LU" begin
          A_cpu = sprand(T, n, n, 0.05) + I
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)
          res = cudss_lu(T, INT, A_cpu, x_cpu, b_cpu)
          @test res ≤ √eps(R)
        end
        @testset "LDLᵀ / LDLᴴ" begin
          A_cpu = sprand(T, n, n, 0.05) + I
          A_cpu = A_cpu + A_cpu'
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)
          @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
            res = cudss_ldlt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
            @test res ≤ √eps(R)
          end
        end
        @testset "LLᵀ / LLᴴ" begin
          A_cpu = sprand(T, n, n, 0.01)
          A_cpu = A_cpu * A_cpu' + I
          x_cpu = zeros(T, n)
          b_cpu = rand(T, n)
          @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
            res = cudss_llt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
            @test res ≤ √eps(R)
          end
        end
      end
    end
  end
end

function hybrid_memory_mode()
  function hybrid_lu(T, INT, A_cpu, x_cpu, b_cpu)
    A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    solver = CudssSolver(A_gpu, "G", 'F')
    cudss_set(solver, "hybrid_memory_mode", 1)

    cudss("analysis", solver, x_gpu, b_gpu)
    nbytes_gpu = cudss_get(solver, "hybrid_device_memory_min")
    cudss_set(solver, "hybrid_device_memory_limit", nbytes_gpu)

    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - A_gpu * x_gpu
    return norm(r_gpu)
  end

  function hybrid_ldlt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "S" : "H"
    solver = CudssSolver(A_gpu, structure, uplo)
    cudss_set(solver, "hybrid_memory_mode", 1)

    cudss("analysis", solver, x_gpu, b_gpu)
    nbytes_gpu = cudss_get(solver, "hybrid_device_memory_min")
    cudss_set(solver, "hybrid_device_memory_limit", nbytes_gpu)

    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * x_gpu
    return norm(r_gpu)
  end

  function hybrid_llt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
    if uplo == 'L'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> tril)
    elseif uplo == 'U'
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
    else
      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu)
    end
    x_gpu = CuVector(x_cpu)
    b_gpu = CuVector(b_cpu)

    structure = T <: Real ? "SPD" : "HPD"
    solver = CudssSolver(A_gpu, structure, uplo)
    cudss_set(solver, "hybrid_memory_mode", 1)

    cudss("analysis", solver, x_gpu, b_gpu)
    nbytes_gpu = cudss_get(solver, "hybrid_device_memory_min")
    cudss_set(solver, "hybrid_device_memory_limit", nbytes_gpu)

    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)

    r_gpu = b_gpu - CuSparseMatrixCSR{T,INT}(A_cpu) * x_gpu
    return norm(r_gpu)
  end

  n = 20
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      @testset "LU" begin
        A_cpu = sprand(T, n, n, 0.05) + I
        x_cpu = zeros(T, n)
        b_cpu = rand(T, n)
        res = hybrid_lu(T, INT, A_cpu, x_cpu, b_cpu)
        @test res ≤ √eps(R)
      end
      @testset "LDLᵀ / LDLᴴ" begin
        A_cpu = sprand(T, n, n, 0.05) + I
        A_cpu = A_cpu + A_cpu'
        x_cpu = zeros(T, n)
        b_cpu = rand(T, n)
        @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
          res = hybrid_ldlt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
          @test res ≤ √eps(R)
        end
      end
      @testset "LLᵀ / LLᴴ" begin
        A_cpu = sprand(T, n, n, 0.01)
        A_cpu = A_cpu * A_cpu' + I
        x_cpu = zeros(T, n)
        b_cpu = rand(T, n)
        @testset "uplo = $uplo" for uplo in ('L', 'U', 'F')
          res = hybrid_llt(T, INT, A_cpu, x_cpu, b_cpu, uplo)
          @test res ≤ √eps(R)
        end
      end
    end
  end
end

function refactorization_cholesky()
  @testset "precision = $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "integer = $INT" for INT in (Cint,) # Int64)
      R = real(T)
      n = 100
      p = 5
      A_cpu = sprand(T, n, n, 0.01)
      A_cpu = A_cpu * A_cpu' - 20 * I
      X_cpu = zeros(T, n, p)
      B_cpu = rand(T, n, p)

      A_gpu = CuSparseMatrixCSR{T,INT}(A_cpu |> triu)
      X_gpu = CuMatrix(X_cpu)
      B_gpu = CuMatrix(B_cpu)

      structure = T <: Real ? "SPD" : "HPD"
      solver = CudssSolver(A_gpu, structure, 'U')

      cudss("analysis", solver, X_gpu, B_gpu)
      cudss("factorization", solver, X_gpu, B_gpu)
      cudss("solve", solver, X_gpu, B_gpu)

      info = cudss_get(solver, "info")
      @test info == 1

      A_gpu = A_gpu + 21 * I
      @assert A_gpu isa CuSparseMatrixCSR{T,INT}
      cudss_update(solver, A_gpu)

      cudss("refactorization", solver, X_gpu, B_gpu)
      cudss("solve", solver, X_gpu, B_gpu)

      info = cudss_get(solver, "info")
      @test info == 0
    end
  end
end

# A device memory handler that serves the first `budget` requests from a preallocated buffer
# and refuses every later one.
mutable struct BudgetPool
  buffer::CuVector{UInt8}
  offset::Int
  budget::Int
  refused::Int
  live::Dict{Ptr{Cvoid},Int}
end
BudgetPool(budget) = BudgetPool(CuVector{UInt8}(undef, 2^26), 0, budget, 0, Dict{Ptr{Cvoid},Int}())

function budget_alloc(ctx::Ptr{Cvoid}, ptr::Ptr{Ptr{Cvoid}}, size::Csize_t, stream::CUDACore.CUstream)::Cint
  pool = unsafe_pointer_to_objref(ctx)::BudgetPool
  if size == 0  # NULL, as from cudaMalloc
    unsafe_store!(ptr, C_NULL)
    return Cint(0)
  end
  offset = cld(pool.offset, 256) * 256
  if pool.budget == 0 || offset + size > length(pool.buffer)
    pool.refused += 1
    return Cint(1)
  end
  p = Ptr{Cvoid}(UInt(pointer(pool.buffer)) + offset)
  pool.offset = offset + size
  pool.budget -= 1
  pool.live[p] = size
  unsafe_store!(ptr, p)
  return Cint(0)
end

function budget_free(ctx::Ptr{Cvoid}, ptr::Ptr{Cvoid}, size::Csize_t, stream::CUDACore.CUstream)::Cint
  pool = unsafe_pointer_to_objref(ctx)::BudgetPool
  (ptr == C_NULL) || delete!(pool.live, ptr)
  return Cint(0)
end

# Counts CUDACore's full reclaims: `reclaim()` drops every registered `Reclaimable`, then collects
# garbage.
mutable struct ReclaimCounter <: CUDACore.Reclaimable
  count::Int
end
CUDACore.drop!(counter::ReclaimCounter) = (counter.count += 1; nothing)

function refused_device_memory()
  reclaims = CUDACore.register_reclaimable!(ReclaimCounter(0))
  n = 100
  A_cpu = sprand(Float64, n, n, 0.05) + I
  A_gpu = CuSparseMatrixCSR(A_cpu)
  x_gpu = CuVector{Float64}(undef, n)
  b_gpu = CuVector(rand(n))
  @testset "budget = $budget" for budget in (0, 3)
    pool = BudgetPool(budget)
    handler = CUDSS.cudssDeviceMemHandler_t(pointer_from_objref(pool),
                                            @cfunction(budget_alloc, Cint, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t, CUDACore.CUstream)),
                                            @cfunction(budget_free, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t, CUDACore.CUstream)),
                                            ntuple(_ -> Cchar(0), 64))
    # a handle of its own, as the handler stays with the handle
    handle = CUDSS.cudssCreate()
    CUDSS.cudssSetStream(handle, stream())
    GC.@preserve pool begin
      CUDSS.cudssSetDeviceMemHandler(handle, Ref(handler))
      solver = CudssSolver(CudssMatrix(A_gpu, "G", 'F'), CudssConfig(), CudssData(handle))

      # the analysis runs once and is not retried; the data object is destroyed, which returns every
      # buffer the handler served, and memory is reclaimed, before the error
      before = reclaims.count
      @test_throws OutOfGPUMemoryError cudss("analysis", solver, x_gpu, b_gpu)
      @test pool.refused == 1
      @test isempty(pool.live)
      @test reclaims.count == before + 1

      # the solver refuses further phases and data parameters
      @test_throws ArgumentError cudss("analysis", solver, x_gpu, b_gpu)
      @test_throws ArgumentError lu!(solver, A_gpu)
      @test_throws ArgumentError cudss_get(solver, "lu_nnz")
      @test pool.refused == 1
      @test reclaims.count == before + 1

      # its finalizer does not destroy it again
      finalize(solver.data)
      CUDSS.cudssSetDeviceMemHandler(handle, C_NULL)  # fails while buffers are live
    end
    CUDSS.cudssDestroy(handle)
  end
end

function cudss_threading_layer()
  path = CUDSS.threading_layer()
  Sys.islinux() && @test path isa String && isfile(path)
  (path === nothing) && return

  # Paths that are not a threading layer are rejected when they are set
  @test_throws ErrorException CUDSS.set_threading_layer(joinpath(tempdir(), "libcudss_mtlayer_missing.so"))
  @test_throws ErrorException CUDSS.set_threading_layer(CUDSS.libcudss)
  @test CUDSS.THREADING_LAYER[] == ""

  # 3D Laplacian on a 16 × 16 × 16 grid
  m = 16
  L = spdiagm(-1 => fill(-1.0, m-1), 0 => fill(2.0, m), 1 => fill(-1.0, m-1))
  Id = sparse(1.0I, m, m)
  A_cpu = kron(Id, kron(Id, L)) + kron(Id, kron(L, Id)) + kron(L, kron(Id, Id))
  b_cpu = rand(size(A_cpu, 1))
  A_gpu = CuSparseMatrixCSR(A_cpu)
  b_gpu = CuVector(b_cpu)

  function laplacian_solve(nthreads)
    x_gpu = similar(b_gpu)
    solver = CudssSolver(A_gpu, "SPD", 'F')
    (nthreads === nothing) || cudss_set(solver, "host_nthreads", nthreads)
    cudss("analysis", solver, x_gpu, b_gpu)
    cudss("factorization", solver, x_gpu, b_gpu)
    cudss("solve", solver, x_gpu, b_gpu)
    return solver.data.handle, cudss_get(solver, "lu_nnz"), norm(b_cpu - A_cpu * Array(x_gpu))
  end

  handle, nz, res = laplacian_solve(nothing)
  @test res ≤ √eps() * norm(b_cpu)
  try
    CUDSS.set_threading_layer()
    @test CUDSS.THREADING_LAYER[] == path
    @testset "host_nthreads = $nthreads" for nthreads in (nothing, 2)
      mt_handle, mt_nz, mt_res = laplacian_solve(nthreads)
      @test mt_handle != handle
      @test mt_nz == nz
      @test mt_res ≤ √eps() * norm(b_cpu)
    end
    @testset "generic API" begin
      F = lu(A_gpu)
      @test F.data.handle != handle
      x_gpu = F \ b_gpu
      @test norm(b_cpu - A_cpu * Array(x_gpu)) ≤ √eps() * norm(b_cpu)
    end
  finally
    CUDSS.set_threading_layer(nothing)
  end
  # The solvers created afterwards use the handle without a threading layer again
  @test CudssData().handle == handle
end
