module {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<8xf32>
    %r = stablehlo.add %arg0, %c : tensor<8xf32>
    return %r : tensor<8xf32>
  }
}
