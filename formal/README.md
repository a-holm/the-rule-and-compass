# formal

Lean 4 models of rcsr functions with machine-checked theorems. The toolchain comes from `formal/core/lean-toolchain` through elan. Details: [../docs/formal-verification.md](../docs/formal-verification.md).

```sh
cd formal/core
lake build --wfail
lake env lean --run Audit.lean > /tmp/audit.out
diff /tmp/audit.out ../THEOREMS.txt
```

The math package needs Mathlib. Link the shared packages first, then build under the lock:

```sh
verksted/_tools/formal-packages.sh .
cd formal/math
flock "$(readlink -f .lake/packages)/../build.lock" lake build
lake env lean --run Audit.lean > /tmp/audit-math.out
diff /tmp/audit-math.out ../THEOREMS.math.txt
```

The float package needs Mathlib and FloatLib. It has its own shared packages (first population: [../docs/formal-verification.md](../docs/formal-verification.md), section "Mathlib package"):

```sh
verksted/_tools/formal-packages.sh . float
cd formal/float
flock "$(readlink -f .lake/packages)/../build.lock" lake build --wfail
lake env lean --run Audit.lean > /tmp/audit-float.out
diff /tmp/audit-float.out ../THEOREMS.float.txt
```
