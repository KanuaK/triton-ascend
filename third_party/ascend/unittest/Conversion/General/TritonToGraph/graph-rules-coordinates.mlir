// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=8' --verify-each | FileCheck %s
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=7' --verify-each | FileCheck %s --check-prefix=OFF
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=8' --verify-each | triton-opt -graph-optimize='rule-mask=0 compute-rule-mask=8' --verify-each | FileCheck %s

// The original dividend may be negative. Reuse the quotient on the other edge.
// CHECK-LABEL: tt.func @reconstruct(
// CHECK: %[[Q:.*]] = arith.divsi
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.remsi
// CHECK: tt.return %arg0, %[[Q]]
// OFF-LABEL: tt.func @reconstruct(
// OFF: arith.addi
tt.func @reconstruct(%x: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>) {
  %d = arith.constant dense<7> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %p = arith.muli %q, %d : tensor<8xi32>
  %r = arith.remsi %x, %d : tensor<8xi32>
  %s = arith.addi %p, %r : tensor<8xi32>
  tt.return %s, %q : tensor<8xi32>, tensor<8xi32>
}

// CHECK-LABEL: tt.func @split(
// CHECK-NOT: arith.divsi
// CHECK: arith.shrui
// CHECK: arith.andi
// CHECK-NOT: arith.muli
// CHECK: arith.andi
// CHECK-NEXT: tt.return
// OFF-LABEL: tt.func @split(
// OFF: arith.divsi
// OFF: arith.remsi
tt.func @split() -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %x = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %d = arith.constant dense<4> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %r = arith.remsi %x, %d : tensor<8xi32>
  %p = arith.muli %q, %d : tensor<8xi32>
  %s = arith.subi %x, %p : tensor<8xi32>
  tt.return %q, %r, %s : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}

// Signed interval [-4,3]. The endpoints are strict.
// CHECK-LABEL: tt.func @bounds(
// CHECK: %[[Y:.+]] = arith.subi
// CHECK: %[[R:.+]] = arith.remsi
// CHECK-NEXT: tt.return %[[Y]], %[[R]]
tt.func @bounds() -> (tensor<8xi32>, tensor<8xi32>) {
  %x = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %d = arith.constant dense<4> : tensor<8xi32>
  %e = arith.constant dense<5> : tensor<8xi32>
  %y = arith.subi %x, %d : tensor<8xi32>
  %ok = arith.remsi %y, %e : tensor<8xi32>
  %edge = arith.remsi %y, %d : tensor<8xi32>
  tt.return %ok, %edge : tensor<8xi32>, tensor<8xi32>
}

// No grid contract. A last padded program can overflow i32.
// CHECK-LABEL: tt.func @unknown(
// CHECK: arith.divsi
// CHECK: arith.remsi
// CHECK: arith.divsi
// CHECK: arith.remsi
// CHECK: tt.return
tt.func @unknown(%t: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %pid = tt.get_program_id x : i32
  %base = tt.splat %pid : i32 -> tensor<8xi32>
  %x = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %d = arith.constant dense<4> : tensor<8xi32>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %neg = arith.constant dense<-1> : tensor<8xi32>
  %y = arith.addi %base, %x : tensor<8xi32>
  %a = arith.divsi %y, %d : tensor<8xi32>
  %b = arith.remsi %x, %zero : tensor<8xi32>
  %c = arith.divsi %x, %neg : tensor<8xi32>
  %v = math.absi %t : tensor<8xi32>
  %r = arith.remsi %v, %d : tensor<8xi32>
  tt.return %a, %b, %c, %r : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}

// Shared high digits must stay live. The low digit no longer waits for them.
// CHECK-LABEL: tt.func @shared_high(
// CHECK: arith.shrui
// CHECK: %[[HIGH:.+]] = arith.muli
// CHECK-NOT: arith.subi
// CHECK: arith.andi
// CHECK: %[[INNER:.+]] = arith.shrui
// CHECK: tt.return %[[HIGH]], %[[INNER]]
tt.func @shared_high() -> (tensor<32xi32>, tensor<32xi32>) {
  %x = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %d = arith.constant dense<8> : tensor<32xi32>
  %e = arith.constant dense<2> : tensor<32xi32>
  %q = arith.divsi %x, %d : tensor<32xi32>
  %high = arith.muli %d, %q : tensor<32xi32>
  %low = arith.subi %x, %high : tensor<32xi32>
  %inner = arith.divsi %low, %e : tensor<32xi32>
  tt.return %high, %inner : tensor<32xi32>, tensor<32xi32>
}

// Every producer of the reconstructed coordinate has an external use.
// CHECK-LABEL: tt.func @all_shared(
// CHECK: %[[Q:.*]] = arith.divsi
// CHECK: %[[P:.*]] = arith.muli
// CHECK: %[[R:.*]] = arith.remsi
// CHECK-NEXT: tt.return %arg0, %[[Q]], %[[P]], %[[R]]
tt.func @all_shared(%x: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %d = arith.constant dense<7> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %p = arith.muli %d, %q : tensor<8xi32>
  %r = arith.remsi %x, %d : tensor<8xi32>
  %s = arith.addi %p, %r : tensor<8xi32>
  tt.return %s, %q, %p, %r : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}

// Different dividends, different divisors and overflow flags each prevent a join.
// CHECK-LABEL: tt.func @distinct(
// CHECK-COUNT-3: arith.addi
// CHECK: tt.return
tt.func @distinct(%x: tensor<8xi32>, %y: tensor<8xi32>) -> (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) {
  %d = arith.constant dense<7> : tensor<8xi32>
  %e = arith.constant dense<5> : tensor<8xi32>
  %q = arith.divsi %x, %d : tensor<8xi32>
  %p = arith.muli %q, %d : tensor<8xi32>
  %ry = arith.remsi %y, %d : tensor<8xi32>
  %re = arith.remsi %x, %e : tensor<8xi32>
  %rx = arith.remsi %x, %d : tensor<8xi32>
  %a = arith.addi %p, %ry : tensor<8xi32>
  %b = arith.addi %p, %re : tensor<8xi32>
  %c = arith.addi %p, %rx overflow<nsw> : tensor<8xi32>
  tt.return %a, %b, %c : tensor<8xi32>, tensor<8xi32>, tensor<8xi32>
}
