// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=4' --verify-each | FileCheck %s
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=3' --verify-each | FileCheck %s --check-prefix=OFF

// CHECK-LABEL: tt.func @pages(
// CHECK: arith.divsi {{.*}} : i32
// CHECK-NOT: arith.divsi {{.*}} : tensor
// CHECK: arith.remsi {{.*}} : i32
// CHECK-NOT: arith.remsi {{.*}} : tensor
// CHECK: tt.return
// OFF-LABEL: tt.func @pages(
// OFF: arith.divsi {{.*}} : tensor<32xi32>
// OFF: arith.remsi {{.*}} : tensor<32xi32>
tt.func @pages() -> (tensor<32xi32>, tensor<32xi32>) {
  %mask = arith.constant 4096 : i32
  %c32 = arith.constant 32 : i32
  %c128 = arith.constant dense<128> : tensor<32xi32>
  %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %pid = tt.get_program_id x : i32
  %t = arith.remsi %pid, %mask : i32
  %v = arith.muli %t, %c32 : i32
  %b = tt.splat %v : i32 -> tensor<32xi32>
  %x = arith.addi %b, %i : tensor<32xi32>
  %q = arith.divsi %x, %c128 : tensor<32xi32>
  %r = arith.remsi %x, %c128 : tensor<32xi32>
  tt.return %q, %r : tensor<32xi32>, tensor<32xi32>
}

// CHECK-LABEL: tt.func @unbounded(
// CHECK: arith.divsi {{.*}} : tensor<32xi32>
// CHECK: arith.remsi {{.*}} : tensor<32xi32>
tt.func @unbounded(%tile: i32) -> (tensor<32xi32>, tensor<32xi32>) {
  %c32 = arith.constant 32 : i32
  %c128 = arith.constant dense<128> : tensor<32xi32>
  %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %v = arith.muli %tile, %c32 : i32
  %b = tt.splat %v : i32 -> tensor<32xi32>
  %x = arith.addi %b, %i : tensor<32xi32>
  %q = arith.divsi %x, %c128 : tensor<32xi32>
  %r = arith.remsi %x, %c128 : tensor<32xi32>
  tt.return %q, %r : tensor<32xi32>, tensor<32xi32>
}

// CHECK-LABEL: tt.func @negative_lane(
// CHECK: arith.divsi {{.*}} : tensor<32xi32>
// CHECK: arith.remsi {{.*}} : tensor<32xi32>
tt.func @negative_lane() -> (tensor<32xi32>, tensor<32xi32>) {
  %mask = arith.constant 4096 : i32
  %c32 = arith.constant 32 : i32
  %c128 = arith.constant dense<128> : tensor<32xi32>
  %i = tt.make_range {start = -1 : i32, end = 31 : i32} : tensor<32xi32>
  %pid = tt.get_program_id x : i32
  %t = arith.remsi %pid, %mask : i32
  %v = arith.muli %t, %c32 : i32
  %b = tt.splat %v : i32 -> tensor<32xi32>
  %x = arith.addi %b, %i : tensor<32xi32>
  %q = arith.divsi %x, %c128 : tensor<32xi32>
  %r = arith.remsi %x, %c128 : tensor<32xi32>
  tt.return %q, %r : tensor<32xi32>, tensor<32xi32>
}

// CHECK-LABEL: tt.func @one_past_tile(
// CHECK: arith.divsi {{.*}} : tensor<32xi32>
// CHECK: arith.remsi {{.*}} : tensor<32xi32>
tt.func @one_past_tile() -> (tensor<32xi32>, tensor<32xi32>) {
  %mask = arith.constant 4096 : i32
  %c32 = arith.constant 32 : i32
  %c128 = arith.constant dense<128> : tensor<32xi32>
  %i = tt.make_range {start = 1 : i32, end = 33 : i32} : tensor<32xi32>
  %pid = tt.get_program_id x : i32
  %t = arith.remsi %pid, %mask : i32
  %v = arith.muli %t, %c32 : i32
  %b = tt.splat %v : i32 -> tensor<32xi32>
  %x = arith.addi %b, %i : tensor<32xi32>
  %q = arith.divsi %x, %c128 : tensor<32xi32>
  %r = arith.remsi %x, %c128 : tensor<32xi32>
  tt.return %q, %r : tensor<32xi32>, tensor<32xi32>
}
