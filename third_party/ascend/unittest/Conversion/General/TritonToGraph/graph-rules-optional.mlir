// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=4' --verify-each | FileCheck %s
// RUN: triton-opt %s -graph-optimize='rule-mask=0' --verify-each | FileCheck %s --check-prefix=OFF
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=4' --verify-each | triton-opt -graph-optimize='rule-mask=0 compute-rule-mask=4' --verify-each | FileCheck %s

// The two small operands can each be permuted without moving data.
// CHECK-LABEL: tt.func @sink_broadcast(
// CHECK-COUNT-2: tt.reshape
// CHECK: arith.addi
// CHECK-NOT: tt.trans
// CHECK: tt.return
// OFF-LABEL: tt.func @sink_broadcast(
// OFF: tt.trans
tt.func @sink_broadcast(%x: tensor<1x4x1xi32>, %y: tensor<2x1x16xi32>) -> tensor<2x16x4xi32> {
  %a = tt.broadcast %x : tensor<1x4x1xi32> -> tensor<2x4x16xi32>
  %b = tt.broadcast %y : tensor<2x1x16xi32> -> tensor<2x4x16xi32>
  %c = arith.addi %a, %b : tensor<2x4x16xi32>
  %d = tt.trans %c {order = array<i32: 0, 2, 1>} : tensor<2x4x16xi32> -> tensor<2x16x4xi32>
  tt.return %d : tensor<2x16x4xi32>
}

// A real permutation needed for the second input must roll back even
// the temporary reshape/broadcast built for the first input.
// CHECK-LABEL: tt.func @physical_permutation(
// CHECK-NOT: tt.reshape
// CHECK: tt.trans
// CHECK-NEXT: tt.return
tt.func @physical_permutation(%x: tensor<1x4x1xi32>, %y: tensor<1x4x16xi32>) -> tensor<2x16x4xi32> {
  %a = tt.broadcast %x : tensor<1x4x1xi32> -> tensor<2x4x16xi32>
  %b = tt.broadcast %y : tensor<1x4x16xi32> -> tensor<2x4x16xi32>
  %c = arith.addi %a, %b : tensor<2x4x16xi32>
  %d = tt.trans %c {order = array<i32: 0, 2, 1>} : tensor<2x4x16xi32> -> tensor<2x16x4xi32>
  tt.return %d : tensor<2x16x4xi32>
}

// The imported enumerator candidate uses the same matcher and emitter.
// CHECK-LABEL: tt.func @factor(
// CHECK-NOT: arith.addi
// CHECK: arith.select
// CHECK-NEXT: arith.addi
// OFF-LABEL: tt.func @factor(
// OFF-COUNT-2: arith.addi
tt.func @factor(%m: tensor<8xi1>, %x: tensor<8xi64>, %y: tensor<8xi64>, %c: tensor<8xi64>) -> tensor<8xi64> {
  %a = arith.addi %x, %c : tensor<8xi64>
  %b = arith.addi %y, %c : tensor<8xi64>
  %s = arith.select %m, %a, %b : tensor<8xi1>, tensor<8xi64>
  tt.return %s : tensor<8xi64>
}

// CHECK-LABEL: tt.func @zero_savings(
// CHECK-COUNT-2: arith.addi
// CHECK: arith.select
// CHECK-NEXT: tt.return
tt.func @zero_savings(%m: tensor<8xi1>, %x: tensor<8xi32>, %y: tensor<8xi32>, %c: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %a = arith.addi %x, %c : tensor<8xi32>
  %b = arith.addi %y, %c : tensor<8xi32>
  %s = arith.select %m, %a, %b : tensor<8xi1>, tensor<8xi32>
  tt.return %s, %a : tensor<8xi32>, tensor<8xi32>
}

// CHECK-LABEL: tt.func @masked_undef(
// CHECK: tt.load
// CHECK-COUNT-2: arith.addi
// CHECK: arith.select
tt.func @masked_undef(%m: tensor<8xi1>, %x: tensor<8xi32>, %y: tensor<8xi32>, %p: tensor<8x!tt.ptr<i32>>) -> tensor<8xi32> {
  %c = tt.load %p, %m : tensor<8x!tt.ptr<i32>>
  %a = arith.addi %x, %c : tensor<8xi32>
  %b = arith.addi %y, %c : tensor<8xi32>
  %s = arith.select %m, %a, %b : tensor<8xi1>, tensor<8xi32>
  tt.return %s : tensor<8xi32>
}

// CHECK-LABEL: tt.func @flagged(
// CHECK: overflow<nsw>
// CHECK: arith.select
tt.func @flagged(%m: tensor<8xi1>, %x: tensor<8xi32>, %y: tensor<8xi32>, %c: tensor<8xi32>) -> tensor<8xi32> {
  %a = arith.addi %x, %c overflow<nsw> : tensor<8xi32>
  %b = arith.addi %y, %c : tensor<8xi32>
  %s = arith.select %m, %a, %b : tensor<8xi1>, tensor<8xi32>
  tt.return %s : tensor<8xi32>
}
