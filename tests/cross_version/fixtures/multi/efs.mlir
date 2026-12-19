module @jit_evaluate attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<6x3xf64>, %arg1: tensor<3x3xf64>, %arg2: tensor<30xi32>, %arg3: tensor<30xi32>, %arg4: tensor<30x3xi32>, %arg5: tensor<30xi32>) -> (tensor<28xf64> {jax.result_info = "result"}) {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<30xi32>
    %2 = stablehlo.compare LT, %arg2, %1, SIGNED : (tensor<30xi32>, tensor<30xi32>) -> tensor<30xi1>
    %c_0 = stablehlo.constant dense<6> : tensor<i32>
    %3 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<30xi32>
    %4 = stablehlo.add %arg2, %3 : tensor<30xi32>
    %5 = stablehlo.select %2, %4, %arg2 : tensor<30xi1>, tensor<30xi32>
    %6 = stablehlo.broadcast_in_dim %5, dims = [0] : (tensor<30xi32>) -> tensor<30x1xi32>
    %7 = "stablehlo.gather"(%arg0, %6) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<6x3xf64>, tensor<30x1xi32>) -> tensor<30x3xf64>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %8 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<i32>) -> tensor<30xi32>
    %9 = stablehlo.compare LT, %arg3, %8, SIGNED : (tensor<30xi32>, tensor<30xi32>) -> tensor<30xi1>
    %c_2 = stablehlo.constant dense<6> : tensor<i32>
    %10 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<i32>) -> tensor<30xi32>
    %11 = stablehlo.add %arg3, %10 : tensor<30xi32>
    %12 = stablehlo.select %9, %11, %arg3 : tensor<30xi1>, tensor<30xi32>
    %13 = stablehlo.broadcast_in_dim %12, dims = [0] : (tensor<30xi32>) -> tensor<30x1xi32>
    %14 = "stablehlo.gather"(%arg0, %13) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<6x3xf64>, tensor<30x1xi32>) -> tensor<30x3xf64>
    %15 = stablehlo.subtract %7, %14 : tensor<30x3xf64>
    %16 = stablehlo.convert %arg4 : (tensor<30x3xi32>) -> tensor<30x3xf64>
    %17 = stablehlo.dot_general %16, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<30x3xf64>, tensor<3x3xf64>) -> tensor<30x3xf64>
    %18 = stablehlo.add %15, %17 : tensor<30x3xf64>
    %19 = stablehlo.iota dim = 0 : tensor<3x3xi64>
    %20 = stablehlo.iota dim = 1 : tensor<3x3xi64>
    %c_3 = stablehlo.constant dense<0> : tensor<i64>
    %21 = stablehlo.broadcast_in_dim %c_3, dims = [] : (tensor<i64>) -> tensor<3x3xi64>
    %22 = stablehlo.add %19, %21 : tensor<3x3xi64>
    %23 = stablehlo.compare EQ, %22, %20, SIGNED : (tensor<3x3xi64>, tensor<3x3xi64>) -> tensor<3x3xi1>
    %24 = stablehlo.convert %23 : (tensor<3x3xi1>) -> tensor<3x3xf64>
    %25 = stablehlo.add %24, %0 : tensor<3x3xf64>
    %26 = stablehlo.dot_general %18, %25, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<30x3xf64>, tensor<3x3xf64>) -> tensor<30x3xf64>
    %27 = stablehlo.broadcast_in_dim %arg5, dims = [0] : (tensor<30xi32>) -> tensor<30x1xi32>
    %c_4 = stablehlo.constant dense<0> : tensor<i32>
    %28 = stablehlo.broadcast_in_dim %c_4, dims = [] : (tensor<i32>) -> tensor<30x1xi32>
    %29 = stablehlo.compare NE, %27, %28, SIGNED : (tensor<30x1xi32>, tensor<30x1xi32>) -> tensor<30x1xi1>
    %cst_5 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %30:2 = call @_where(%29, %26, %cst_5) : (tensor<30x1xi1>, tensor<30x3xf64>, tensor<f64>) -> (tensor<30x3xf64>, tensor<30x3xi1>)
    %cst_6 = stablehlo.constant dense<1.000000e+01> : tensor<f64>
    %31 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f64>) -> tensor<30x3xf64>
    %32 = stablehlo.multiply %31, %30#0 : tensor<30x3xf64>
    %33 = stablehlo.multiply %32, %32 : tensor<30x3xf64>
    %cst_7 = stablehlo.constant dense<2.000000e+00> : tensor<f64>
    %34 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f64>) -> tensor<30x3xf64>
    %35 = stablehlo.multiply %34, %32 : tensor<30x3xf64>
    %cst_8 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %36 = stablehlo.reduce(%33 init: %cst_8) applies stablehlo.add across dimensions = [1] : (tensor<30x3xf64>, tensor<f64>) -> tensor<30xf64>
    %cst_9 = stablehlo.constant dense<1.600000e+01> : tensor<f64>
    %37 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %38 = stablehlo.divide %36, %37 : tensor<30xf64>
    %cst_10 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %39 = stablehlo.broadcast_in_dim %cst_10, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %40 = stablehlo.subtract %39, %38 : tensor<30xf64>
    %cst_11 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %41 = stablehlo.broadcast_in_dim %cst_11, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %42 = stablehlo.maximum %41, %40 : tensor<30xf64>
    %cst_12 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %43 = stablehlo.broadcast_in_dim %cst_12, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %44 = stablehlo.compare GT, %40, %43, FLOAT : (tensor<30xf64>, tensor<30xf64>) -> tensor<30xi1>
    %cst_13 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %45 = stablehlo.broadcast_in_dim %cst_13, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %46 = stablehlo.compare EQ, %40, %45, FLOAT : (tensor<30xf64>, tensor<30xf64>) -> tensor<30xi1>
    %cst_14 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %47 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %cst_15 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %48 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %cst_16 = stablehlo.constant dense<5.000000e-01> : tensor<f64>
    %49 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %50 = stablehlo.select %46, %49, %48 : tensor<30xi1>, tensor<30xf64>
    %51 = stablehlo.select %44, %47, %50 : tensor<30xi1>, tensor<30xf64>
    %52 = stablehlo.multiply %42, %42 : tensor<30xf64>
    %53 = stablehlo.multiply %52, %42 : tensor<30xf64>
    %54 = stablehlo.multiply %42, %42 : tensor<30xf64>
    %cst_17 = stablehlo.constant dense<3.000000e+00> : tensor<f64>
    %55 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %56 = stablehlo.multiply %55, %54 : tensor<30xf64>
    %57 = stablehlo.convert %arg5 : (tensor<30xi32>) -> tensor<30xf64>
    %58 = stablehlo.multiply %57, %53 : tensor<30xf64>
    %cst_18 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %59 = stablehlo.reduce(%58 init: %cst_18) applies stablehlo.add across dimensions = [0] : (tensor<30xf64>, tensor<f64>) -> tensor<f64>
    %cst_19 = stablehlo.constant dense<36.181999546241251> : tensor<f64>
    %60 = stablehlo.multiply %cst_19, %59 : tensor<f64>
    %cst_20 = stablehlo.constant dense<36.181999546241251> : tensor<f64>
    %cst_21 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %61 = stablehlo.multiply %cst_20, %cst_21 : tensor<f64>
    %62 = stablehlo.broadcast_in_dim %61, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %63 = stablehlo.multiply %57, %62 : tensor<30xf64>
    %64 = stablehlo.multiply %63, %56 : tensor<30xf64>
    %65 = stablehlo.multiply %64, %51 : tensor<30xf64>
    %66 = stablehlo.negate %65 : tensor<30xf64>
    %cst_22 = stablehlo.constant dense<1.600000e+01> : tensor<f64>
    %67 = stablehlo.broadcast_in_dim %cst_22, dims = [] : (tensor<f64>) -> tensor<30xf64>
    %68 = stablehlo.divide %66, %67 : tensor<30xf64>
    %69 = stablehlo.broadcast_in_dim %68, dims = [0] : (tensor<30xf64>) -> tensor<30x3xf64>
    %70 = stablehlo.multiply %69, %35 : tensor<30x3xf64>
    %cst_23 = stablehlo.constant dense<1.000000e+01> : tensor<f64>
    %71 = stablehlo.broadcast_in_dim %cst_23, dims = [] : (tensor<f64>) -> tensor<30x3xf64>
    %72 = stablehlo.multiply %71, %70 : tensor<30x3xf64>
    %73 = call @_where_0(%30#1, %72) : (tensor<30x3xi1>, tensor<30x3xf64>) -> tensor<30x3xf64>
    %74 = stablehlo.dot_general %73, %18, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<30x3xf64>, tensor<30x3xf64>) -> tensor<3x3xf64>
    %75 = stablehlo.transpose %74, dims = [1, 0] : (tensor<3x3xf64>) -> tensor<3x3xf64>
    %76 = stablehlo.dot_general %73, %25, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<30x3xf64>, tensor<3x3xf64>) -> tensor<30x3xf64>
    %77 = stablehlo.negate %76 : tensor<30x3xf64>
    %cst_24 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %78 = stablehlo.broadcast_in_dim %cst_24, dims = [] : (tensor<f64>) -> tensor<6x3xf64>
    %79 = "stablehlo.scatter"(%78, %13, %77) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg6: tensor<f64>, %arg7: tensor<f64>):
      %88 = stablehlo.add %arg6, %arg7 : tensor<f64>
      stablehlo.return %88 : tensor<f64>
    }) : (tensor<6x3xf64>, tensor<30x1xi32>, tensor<30x3xf64>) -> tensor<6x3xf64>
    %cst_25 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %80 = stablehlo.broadcast_in_dim %cst_25, dims = [] : (tensor<f64>) -> tensor<6x3xf64>
    %81 = "stablehlo.scatter"(%80, %6, %76) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg6: tensor<f64>, %arg7: tensor<f64>):
      %88 = stablehlo.add %arg6, %arg7 : tensor<f64>
      stablehlo.return %88 : tensor<f64>
    }) : (tensor<6x3xf64>, tensor<30x1xi32>, tensor<30x3xf64>) -> tensor<6x3xf64>
    %82 = stablehlo.add %79, %81 : tensor<6x3xf64>
    %83 = stablehlo.reshape %60 : (tensor<f64>) -> tensor<1xf64>
    %84 = stablehlo.reshape %82 : (tensor<6x3xf64>) -> tensor<18xf64>
    %85 = stablehlo.negate %84 : tensor<18xf64>
    %86 = stablehlo.reshape %75 : (tensor<3x3xf64>) -> tensor<9xf64>
    %87 = stablehlo.concatenate %83, %85, %86, dim = 0 : (tensor<1xf64>, tensor<18xf64>, tensor<9xf64>) -> tensor<28xf64>
    return %87 : tensor<28xf64>
  }
  func.func private @_where(%arg0: tensor<30x1xi1>, %arg1: tensor<30x3xf64>, %arg2: tensor<f64>) -> (tensor<30x3xf64>, tensor<30x3xi1>) {
    %0 = stablehlo.convert %arg2 : tensor<f64>
    %1 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<30x1xi1>) -> tensor<30x3xi1>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f64>) -> tensor<30x3xf64>
    %3 = stablehlo.select %1, %arg1, %2 : tensor<30x3xi1>, tensor<30x3xf64>
    return %3, %1 : tensor<30x3xf64>, tensor<30x3xi1>
  }
  func.func private @_where_0(%arg0: tensor<30x3xi1>, %arg1: tensor<30x3xf64>) -> tensor<30x3xf64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<30x3xf64>
    %1 = stablehlo.select %arg0, %arg1, %0 : tensor<30x3xi1>, tensor<30x3xf64>
    return %1 : tensor<30x3xf64>
  }
}
