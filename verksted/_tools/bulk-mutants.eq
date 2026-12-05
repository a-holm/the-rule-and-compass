# Equivalent mutants of bulk-mutants.list: no input changes the output. Format: id reason.
# Each is also uncaught in every seed at 1,000,000 vectors per model.
ce-05 partial_cmp is None only for NaN, and the branch is reached only for class 0 (no NaN)
ce-06 class 1 (+inf) against +inf compares Equal on both paths
cp-07 an empty piece (a, a) is dropped by the retain in usable, the only caller of subtract
cp-08 an empty piece (b, b) is dropped by the retain in usable, the only caller of subtract
iv-15 the branch is reached only when inside(train) is false, so the added condition is true
lb-14 the Ok or Err result depends on purge only through reaches, which takes purge.max(1); the other uses of purge build the error text, which the vector does not hold
lb-15 the Ok or Err result depends on embargo only through reaches, which takes embargo.max(0); `lockbox.end + embargo` is error text only
lb-20 reaches takes purge.max(1), so purge 0 and 1 are the same
rr-02 u8 max returns CERTAIN when either side is CERTAIN
rr-22 a point divisor inside the guard zone returns NAN_ROW earlier
rr-23 inherited is NO or MAYBE here, so MAYBE.max(inherited) is MAYBE
rr-34 lo < 0 and hi == 0 gives the same endpoints on both arms; the zero sign is normalised in the vector
rr-44 exp_raw already applies max(0.0) to the lower end
rr-63 adding +0.0 changes only the sign of a zero, which the vector normalises
lc-05 NaN endpoints do not reach the min and max helpers of the replay: the corner check returns first
lf-04 bits equal to the infinity pattern are replaced by the infinity pattern itself
