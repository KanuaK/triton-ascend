// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=2 compile-on-910-95=true' --verify-each | FileCheck %s
// RUN: triton-opt %s -graph-optimize='rule-mask=0 compute-rule-mask=1 compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=OFF

// Both additions and equality can be commuted. Keep the externally
// consumed count and the original histogram's attributes.
// CHECK-LABEL: tt.func @shared_count(
// CHECK: "tt.reduce"
// CHECK: arith.constant dense<-1>
// CHECK: tt.histogram {{.*}}test.provenance
// CHECK-NOT: arith.subi
// CHECK-NOT: tt.histogram
// CHECK: tt.return
// OFF-LABEL: tt.func @shared_count(
// OFF: tt.histogram
// OFF: arith.subi
tt.func @shared_count(%x: tensor<16xi32>, %m: tensor<16xi1>, %n: tensor<16xi1>) -> (tensor<8xi32>, i32) {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v {test.provenance = "test"} : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %one, %m : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %a : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %zero, %bins : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %h, %count : tensor<8xi32>, i32
}

// CHECK-LABEL: tt.func @wrong_mask(
// CHECK: tt.histogram
// CHECK: arith.subi
tt.func @wrong_mask(%x: tensor<16xi32>, %m: tensor<16xi1>, %n: tensor<16xi1>) -> (tensor<8xi32>, i32) {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v {test.provenance = "test"} : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %one, %n : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %a : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %zero, %bins : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %h, %count : tensor<8xi32>, i32
}

// CHECK-LABEL: tt.func @wrong_bins(
// CHECK: tt.histogram
// CHECK: arith.subi
tt.func @wrong_bins(%x: tensor<16xi32>, %m: tensor<16xi1>, %n: tensor<16xi1>) -> (tensor<8xi32>, i32) {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v {test.provenance = "test"} : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %one, %m : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %a : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 1 : i32, end = 9 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %zero, %bins : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %h, %count : tensor<8xi32>, i32
}

// CHECK-LABEL: tt.func @wrong_reducer(
// CHECK: tt.histogram
// CHECK: arith.subi
tt.func @wrong_reducer(%x: tensor<16xi32>, %m: tensor<16xi1>, %n: tensor<16xi1>) -> (tensor<8xi32>, i32) {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v {test.provenance = "test"} : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %one, %m : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %b : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %zero, %bins : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %h, %count : tensor<8xi32>, i32
}

// CHECK-LABEL: tt.func @poison_overflow(
// CHECK: tt.histogram
// CHECK: arith.subi
tt.func @poison_overflow(%x: tensor<16xi32>, %m: tensor<16xi1>, %n: tensor<16xi1>) -> (tensor<8xi32>, i32) {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v {test.provenance = "test"} : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %one, %m : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %a overflow<nsw> : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %zero, %bins : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %h, %count : tensor<8xi32>, i32
}

// CHECK-LABEL: tt.func @shared_hist(
// CHECK: tt.histogram
// CHECK: arith.subi
tt.func @shared_hist(%x: tensor<16xi32>, %m: tensor<16xi1>, %n: tensor<16xi1>) -> (tensor<8xi32>, tensor<8xi32>, i32) {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v {test.provenance = "test"} : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %one, %m : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %b, %a : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %zero, %bins : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %hist, %h, %count : tensor<8xi32>, tensor<8xi32>, i32
}

// A later radix round uses values from a previous scan and reduction.
// CHECK-LABEL: tt.func @after_scan(
// CHECK: "tt.scan"
// CHECK: "tt.reduce"
// CHECK-NOT: "tt.reduce"
// CHECK: arith.constant dense<-1>
// CHECK: tt.histogram
// CHECK-NOT: arith.subi
// CHECK: tt.return
tt.func @after_scan(%x: tensor<16xi32>) -> tensor<8xi32> {
  %z = arith.constant dense<0> : tensor<16xi32>
  %one = arith.constant dense<true> : tensor<16xi1>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %scan = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %a, %b : i32
    tt.scan.return %sum : i32
  }) : (tensor<16xi32>) -> tensor<16xi32>
  %previous = "tt.reduce"(%scan) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %a, %b : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %pivot = tt.splat %previous : i32 -> tensor<16xi32>
  %m = arith.cmpi eq, %x, %pivot : tensor<16xi32>
  %v = arith.select %m, %x, %z : tensor<16xi1>, tensor<16xi32>
  %hist = tt.histogram %v : tensor<16xi32> -> tensor<8xi32>
  %inv = arith.xori %m, %one : tensor<16xi1>
  %ext = arith.extui %inv : tensor<16xi1> to tensor<16xi32>
  %count = "tt.reduce"(%ext) ({
  ^bb0(%a: i32, %b: i32):
    %sum = arith.addi %a, %b : i32
    tt.reduce.return %sum : i32
  }) {axis = 0 : i32} : (tensor<16xi32>) -> i32
  %t = tt.splat %count : i32 -> tensor<8xi32>
  %bins = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %iszero = arith.cmpi eq, %bins, %zero : tensor<8xi32>
  %fix = arith.select %iszero, %t, %zero : tensor<8xi1>, tensor<8xi32>
  %h = arith.subi %hist, %fix : tensor<8xi32>
  tt.return %h : tensor<8xi32>
}
