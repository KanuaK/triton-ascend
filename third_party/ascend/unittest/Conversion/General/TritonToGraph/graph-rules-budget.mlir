// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=4 max-rewrites-per-function=1' --verify-each | FileCheck %s
// RUN: not triton-opt %s -graph-optimize='compute-rule-mask=16' 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: unknown compute-rule-mask bits

// Only the first private pair may be factored under a budget of one.
// CHECK-LABEL: tt.func @one_rewrite(
// CHECK: arith.select
// CHECK-NEXT: arith.addi
// CHECK-NEXT: arith.addi
// CHECK-NEXT: arith.addi
// CHECK-NEXT: arith.select
// CHECK-NEXT: tt.return
tt.func @one_rewrite(%m: tensor<8xi1>, %x: tensor<8xi32>, %y: tensor<8xi32>, %c: tensor<8xi32>, %d: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %a = arith.addi %x, %c : tensor<8xi32>
  %b = arith.addi %y, %c : tensor<8xi32>
  %s = arith.select %m, %a, %b : tensor<8xi1>, tensor<8xi32>
  %e = arith.addi %x, %d : tensor<8xi32>
  %f = arith.addi %y, %d : tensor<8xi32>
  %t = arith.select %m, %e, %f : tensor<8xi1>, tensor<8xi32>
  tt.return %s, %t : tensor<8xi32>, tensor<8xi32>
}
