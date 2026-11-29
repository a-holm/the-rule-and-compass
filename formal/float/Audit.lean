import Lean
open Lean

/-!
Trust audit of the compiled package. Run: `lake env lean --run Audit.lean [Module ...]` (default module: `RcsrFloat`).

Prints one line per theorem under the namespace `Rcsr.FloatLaws`, sorted: `<full name> kernel`.
Exit 0 when every theorem depends only on `propext`, `Classical.choice` and `Quot.sound`; exit 1 otherwise, with the
offending names on stderr.

Derived from `../core/Audit.lean`: the allow-list is the three standard names only, because no proof of this package
uses the SAT tactic.
-/

/-- The three standard names every Lean development may depend on. -/
def standardNames : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let mods := if args.isEmpty then [`RcsrFloat] else args.map String.toName
  let env ← importModules (mods.toArray.map fun m => { module := m }) {}
  let root := `Rcsr.FloatLaws
  let mut names : Array Name := #[]
  for (n, ci) in env.constants.toList do
    if root.isPrefixOf n && !n.isInternalDetail then
      if let .thmInfo _ := ci then names := names.push n
  names := names.qsort (fun a b => a.toString < b.toString)
  let mut bad : Array String := #[]
  for n in names do
    let (axs, _) ← (collectAxioms n : CoreM (Array Name)).toIO
      { fileName := "<audit>", fileMap := default } { env := env }
    let other := axs.filter fun a => !standardNames.contains a
    IO.println s!"{n} kernel"
    if !other.isEmpty then bad := bad.push s!"{n}: {other.toList}"
  if !bad.isEmpty then
    IO.eprintln s!"rcsr_audit: names outside the allow-list:\n{String.intercalate "\n" bad.toList}"
    return 1
  IO.eprintln s!"rcsr_audit: {names.size} theorems, allow-list holds"
  return 0
