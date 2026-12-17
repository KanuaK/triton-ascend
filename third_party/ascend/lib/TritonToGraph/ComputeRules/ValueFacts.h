// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_ASCEND_COMPUTE_RULES_VALUE_FACTS_H
#define TRITON_ASCEND_COMPUTE_RULES_VALUE_FACTS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"

namespace mlir::triton::cfg {
bool plainIntegerOp(Operation *op);
bool isWrappingSum(Operation *op);

// Assumptions of a proof about a symbolic input, checked on its SSA binding.
// Definedness is independent of whether repeated uses denote the same value.
bool hasStableUses(Value value);
bool fitsSignedInterval(Value value, int32_t lower, int32_t upper,
                        llvm::ArrayRef<int32_t> grid = {});
} // namespace mlir::triton::cfg
#endif
