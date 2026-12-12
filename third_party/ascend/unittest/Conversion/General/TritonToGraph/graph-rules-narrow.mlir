// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=1 compile-on-910-95=true' --verify-each | FileCheck %s
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=2 compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=OFF
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=7 compile-on-910-95=false' --verify-each | FileCheck %s --check-prefix=OFF

// CHECK-LABEL: tt.func @bounded(
// CHECK: arith.andi {{.*}} : tensor<16xi32>
// CHECK: arith.ori {{.*}} : tensor<16xi32>
// CHECK: arith.xori {{.*}} : tensor<16xi32>
// CHECK: arith.shrui {{.*}} : tensor<16xi32>
// CHECK: arith.cmpi eq, {{.*}} : tensor<16xi32>
// CHECK: arith.select {{.*}} : tensor<16xi1>, tensor<16xi32>
// OFF-LABEL: tt.func @bounded(
// OFF: arith.andi {{.*}} : tensor<16xi64>
// OFF: arith.shrsi {{.*}} : tensor<16xi64>
// OFF: arith.cmpi eq, {{.*}} : tensor<16xi64>
tt.func @bounded(%x: tensor<16xi32>, %y: tensor<16xi32>, %m: tensor<16xi1>) -> (tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi1>, tensor<16xi64>) {
  %a = arith.extui %x : tensor<16xi32> to tensor<16xi64>
  %b = arith.extui %y : tensor<16xi32> to tensor<16xi64>
  %shift = arith.constant dense<31> : tensor<16xi64>
  %c = arith.constant dense<4294967295> : tensor<16xi64>
  %and = arith.andi %a, %b : tensor<16xi64>
  %or = arith.ori %a, %b : tensor<16xi64>
  %xor = arith.xori %a, %b : tensor<16xi64>
  %shr = arith.shrsi %b, %shift : tensor<16xi64>
  %cmp = arith.cmpi eq, %a, %b : tensor<16xi64>
  %sel = arith.select %m, %c, %b : tensor<16xi1>, tensor<16xi64>
  tt.return %and, %or, %xor, %shr, %cmp, %sel : tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi1>, tensor<16xi64>
}

// CHECK-LABEL: tt.func @either_side(
// CHECK-COUNT-2: arith.andi {{.*}} : tensor<16xi32>
// CHECK: arith.andi {{.*}} : tensor<16xi64>
// CHECK: arith.shrui {{.*}} : tensor<16xi64>
// CHECK: arith.cmpi ne, {{.*}} : tensor<16xi64>
// CHECK: arith.cmpi eq, {{.*}} : tensor<16xi64>
// OFF-LABEL: tt.func @either_side(
// OFF-COUNT-3: arith.andi {{.*}} : tensor<16xi64>
tt.func @either_side(%x: tensor<16xi64>, %y: tensor<16xi64>, %s: tensor<16xi64>) -> (tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi1>, tensor<16xi1>) {
  %mask = arith.constant dense<255> : tensor<16xi64>
  %high = arith.constant dense<4294967296> : tensor<16xi64>
  %a = arith.andi %mask, %x : tensor<16xi64>
  %b = arith.andi %y, %mask : tensor<16xi64>
  %c = arith.andi %x, %high : tensor<16xi64>
  %d = arith.shrui %a, %s : tensor<16xi64>
  %e = arith.cmpi ne, %a, %b : tensor<16xi64>
  %f = arith.cmpi eq, %a, %x : tensor<16xi64>
  tt.return %a, %b, %c, %d, %e, %f : tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi64>, tensor<16xi1>, tensor<16xi1>
}
