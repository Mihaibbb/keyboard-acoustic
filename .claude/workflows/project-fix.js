export const meta = {
  name: 'project-fix',
  description: 'Opus fixers work the audit backlog in file-disjoint groups (test-first, minimal fixes), then one integrator runs the full suite, checks seams and reviews the diff',
  whenToUse: 'After project-audit: pass its backlog groups (as files) to fix the confirmed problems',
  phases: [
    { title: 'Fix', detail: 'one opus fixer per group; waves run in order, groups inside a wave in parallel', model: 'opus' },
    { title: 'Integrate', detail: 'full suite, cross-group seams, diff review against the backlog, holdout regression check', model: 'opus' },
  ],
}

const ROOT = args.root
const PY = args.python
const SCRATCH = args.scratch
const BACKLOG_DIR = args.backlogDir
const MODEL = args.model || 'opus'
const GROUPS = args.groups   // [{n, name, owned_files}]
const WAVES = args.waves     // [[1,2,3],[4]]

const RULES = `
Project: ${ROOT} — "keyboard-acoustic", educational Python project for acoustic keystroke recognition (src/, tests/).
Interpreter: ${PY} (Python 3.12). Tests: cd ${ROOT} && ${PY} -m pytest -q -p no:cacheprovider <files>
Baseline before any fix: 45 tests passed.
The working tree already contained the owner's UNCOMMITTED work before this run (README.md, src/cli.py, src/compare.py,
src/config.py, src/predict.py modified; src/lexdecode.py and tests/test_lexdecode.py new). That work is intentional —
build on it, never revert it. A pristine pre-fix copy is at ${SCRATCH}/pre-fix-backup.tgz (read-only reference).

HARD RULES:
- Never modify, create or delete anything under data/, models/, reports/, demo_data/. Reading them is fine. If a
  command you want to run would write there (e.g. evaluate writing reports), point its output at a directory under
  ${SCRATCH} instead, or do not run it.
- Do not delete any existing file or directory in the repo, and do not run git commands that change state (no add,
  commit, rm, stash, checkout, restore, reset). No pip install. No network.
- Never start real audio recording or real keyboard listeners (sounddevice / pynput): use fakes in tests.
- Tests write only to pytest's tmp_path.
- User-facing strings in this project are in Romanian; keep new messages in the same language and style as neighbours.
- Minimal, surgical changes. No drive-by refactors, renames, reformatting, type-hint or docstring sweeps.
`

const FIX_SCHEMA = {
  type: 'object',
  properties: {
    tasks: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          status: { type: 'string', enum: ['fixed', 'partial', 'skipped', 'blocked'] },
          files_changed: { type: 'array', items: { type: 'string' } },
          tests_added: { type: 'array', items: { type: 'string' }, description: 'test function names' },
          notes: { type: 'string', description: 'what you did; where you deviated from the backlog fix and why; why skipped/blocked' },
        },
        required: ['id', 'status', 'notes'],
      },
    },
    test_command: { type: 'string' },
    tests_passed: { type: 'integer' },
    tests_failed: { type: 'integer' },
    interface_changes: { type: 'string', description: 'new/changed function signatures, exceptions, attributes, file formats other modules may rely on' },
    needs_integrator: { type: 'string', description: 'anything left for the integration step: failures caused by files you do not own, seams with other groups, open doubts. Empty if none.' },
  },
  required: ['tasks', 'test_command', 'tests_passed', 'tests_failed', 'interface_changes', 'needs_integrator'],
}

const INTEGRATE_SCHEMA = {
  type: 'object',
  properties: {
    full_suite_command: { type: 'string' },
    passed: { type: 'integer' },
    failed: { type: 'integer' },
    failures: { type: 'string', description: 'remaining failing tests with the reason, empty if none' },
    holdout_check: { type: 'string', description: 'command run on the real models/holdout data and the number observed vs the documented 89.5%; or why it was not run' },
    tasks: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          verdict: { type: 'string', enum: ['ok', 'reworked', 'incomplete', 'not-done'] },
          notes: { type: 'string' },
        },
        required: ['id', 'verdict', 'notes'],
      },
    },
    integrator_edits: { type: 'string', description: 'every change you made yourself, file by file' },
    remaining_issues: { type: 'array', items: { type: 'string' } },
    owner_decisions: { type: 'array', items: { type: 'string' }, description: 'things deliberately left for the project owner' },
  },
  required: ['full_suite_command', 'passed', 'failed', 'failures', 'holdout_check', 'tasks', 'integrator_edits', 'remaining_issues', 'owner_decisions'],
}

const byN = {}
GROUPS.forEach(g => { byN[g.n] = g })

const fixerPrompt = (g, earlier) => `You are fixing one group of verified audit findings in a Python project.
${RULES}
YOUR GROUP: ${g.name}
Your backlog: read ${BACKLOG_DIR}/group${g.n}.json in full first. Each task has: problem, evidence (commands and probe
files under ${SCRATCH}/audit/ that already reproduce it — reuse them, do not re-investigate from scratch), the concrete
fix, and the regression test to add. The findings were independently reproduced, so trust them; but if a prescribed
fix turns out to be wrong or to break something when you implement it, use your judgment, keep the change minimal, and
say what you did differently in notes.

FILES YOU OWN — you may edit or create ONLY these:
${g.owned_files.map(f => '  ' + f).join('\n')}
Exception for the stray ".ven" directory, if it is in your backlog: do NOT delete it or any file in it; only add
".ven/" to .gitignore and record in notes that removing it from git ("git rm -r --cached .ven") is left to the owner.

HOW TO WORK, per task, in backlog order (highest severity first):
1. Write the regression test in the owned test file the task names and run it — it should fail for the stated reason.
2. Make the minimal fix. 3. Re-run that test file until green. Then move on.
Skip a task (status "skipped", with the reason) if it turns out not to be worth the risk; do not half-do it silently.

OTHER ENGINEERS are editing OTHER files in this same working tree right now${earlier ? '' : ' (and a later wave will work on the CLI/docs)'}:
- Run only your own test files, never the whole suite — the integration step does that.
- If a test fails because of a file you do not own (import error, changed behaviour mid-edit), wait a minute and retry
  once; if it still fails, do not touch that file — describe it in needs_integrator.
- Where a task depends on another group's change, code against the interface the backlog describes.
- Report every interface you changed (signatures, new exceptions, new attributes, file-format keys) in
  interface_changes so the others can rely on it.
${earlier ? `\nEARLIER GROUPS HAVE FINISHED. Their changes are already in the tree; this is what they reported — rely on the
interfaces as implemented (read the code), not as the backlog guessed them:\n${JSON.stringify(earlier, null, 1)}\n` : ''}
When done, run all your owned test files together once and report the counts.`

const results = []
for (let w = 0; w < WAVES.length; w++) {
  const earlier = results.length
    ? results.map(r => ({ group: r.group, interface_changes: r.out.interface_changes, needs_integrator: r.out.needs_integrator,
        tasks: r.out.tasks.map(t => ({ id: t.id, status: t.status })) }))
    : null
  const wave = await parallel(WAVES[w].map(n => () =>
    agent(fixerPrompt(byN[n], earlier), { label: `fix:G${n}`, phase: 'Fix', schema: FIX_SCHEMA, model: MODEL })
      .then(out => out && ({ group: byN[n].name, n, out }))))
  wave.forEach((r, i) => {
    if (!r) { log(`group G${WAVES[w][i]}: fixer failed — its tasks are NOT done`); return }
    results.push(r)
    const c = {}
    r.out.tasks.forEach(t => { c[t.status] = (c[t.status] || 0) + 1 })
    log(`G${r.n}: ${JSON.stringify(c)}, tests ${r.out.tests_passed} passed / ${r.out.tests_failed} failed`)
  })
}

phase('Integrate')
const failedGroups = GROUPS.filter(g => !results.some(r => r.n === g.n)).map(g => g.name)
const integration = await agent(`You are the integration engineer and final reviewer for a batch of fixes that ${results.length}
engineers just made, group by group, in one shared working tree of a Python project.
${RULES}
(You are the exception to file ownership: you may edit any file under src/, tests/, scripts/, plus README.md,
requirements.txt, pyproject.toml, pytest.ini, .gitignore. All other hard rules apply to you.)

Backlog they worked from: ${BACKLOG_DIR}/group1.json ... group${GROUPS.length}.json (and the whole audit in ${BACKLOG_DIR}/audit-full.json).
To see exactly what THEY changed (as opposed to the owner's earlier uncommitted work), extract
${SCRATCH}/pre-fix-backup.tgz into a fresh directory under ${SCRATCH}/integrate/ and "diff -ru" it against the repo.
${failedGroups.length ? `These groups' fixers FAILED and did nothing; mark their tasks "not-done", do not attempt them: ${failedGroups.join('; ')}\n` : ''}
THEIR REPORTS:
${JSON.stringify(results, null, 1)}

DO, in this order:
1. Run the full suite: cd ${ROOT} && ${PY} -m pytest -q -p no:cacheprovider . Fix every failure at its root cause (a
   seam between two groups is the likely culprit). Never weaken or delete a test to get green; never skip/xfail.
2. Resolve every needs_integrator item and every "blocked"/"partial" task you reasonably can.
3. Review the diff task by task against the backlog: does the change actually fix the stated problem, is the new test
   able to fail (would it catch the bug if the fix were reverted — spot-check the important ones by reasoning or by
   temporarily reverting in a scratch copy, not in the repo), did anyone edit outside the task or break the owner's
   uncommitted lexicon work? Repair what is wrong ("reworked"); report what you cannot repair ("incomplete").
4. Regression check on real artifacts, read-only: the README documents holdout results (lexicon + detector = 89.5%
   weighted). Find the documented command, run it against the existing models/ and data/ (legacy artifacts must still
   load and predict, at most with a warning), with any output files pointed at ${SCRATCH}/integrate/. Report the number.
   If it changed or a legacy artifact no longer loads, that is a regression introduced by the fixes: find and fix it.
5. Check "${PY} -m src.cli --help" and each subcommand's --help still work, and that every command in README.md
   matches the real CLI.
6. Run the full suite twice more at the end and report the final counts.`,
  { label: 'integrate', phase: 'Integrate', schema: INTEGRATE_SCHEMA, model: MODEL })

return { fixers: results.map(r => ({ group: r.group, tasks: r.out.tasks, tests_passed: r.out.tests_passed, tests_failed: r.out.tests_failed, needs_integrator: r.out.needs_integrator })), failedGroups, integration }
