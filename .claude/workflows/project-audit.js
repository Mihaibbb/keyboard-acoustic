export const meta = {
  name: 'project-audit',
  description: 'Opus audit of keyboard-acoustic: 4 read-only review/testing dimensions, adversarial verification by reproduction, then a prioritized file-disjoint fix backlog',
  whenToUse: 'Audit the project and produce a verified, prioritized backlog that the project-fix workflow can consume',
  phases: [
    { title: 'Audit', detail: '4 opus finders: signal pipeline, ML/decoding, CLI/docs/packaging, testing', model: 'opus' },
    { title: 'Verify', detail: 'one adversarial verifier per dimension, reproduces each finding', model: 'opus' },
    { title: 'Backlog', detail: 'dedupe, prioritize, split into file-disjoint fix groups', model: 'opus' },
  ],
}

const cfg = args || {}
const ROOT = cfg.root || '/Volumes/KINGSTON-APFS/Projects/keyboard-acoustic'
const PY = cfg.python || (ROOT + '/.venv/bin/python')
const SCRATCH = cfg.scratch || '/private/tmp/claude-501/s/490491245353/scratchpad/audit'
const MODEL = cfg.model || 'opus'

const CONTEXT = `
Project: ${ROOT} — "keyboard-acoustic", an educational Python project for acoustic keystroke recognition
(record keyboard audio -> segment keystrokes -> MFCC/mel features -> scikit-learn classifier/detector/ensemble ->
decode text, optionally with a lexicon). Source in src/, tests in tests/, ~2000 lines of source.

Environment facts (already checked, do not re-derive):
- Interpreter: ${PY} (Python 3.12). Run tests with: cd ${ROOT} && ${PY} -m pytest -q -p no:cacheprovider
- Baseline: 45 tests pass in ~11s. coverage / pytest-cov may not be installed; do NOT pip install anything.
- The working tree has UNCOMMITTED work that is in scope and deserves extra scrutiny: modified README.md, src/cli.py,
  src/compare.py, src/config.py, src/predict.py; new untracked src/lexdecode.py and tests/test_lexdecode.py.
  See it with: git -C ${ROOT} diff ; git -C ${ROOT} status --short
- data/, models/, reports/, demo_data/ are gitignored local artifacts. You may read them; never modify, retrain
  into, or delete them.

HARD RULES for this audit:
- READ-ONLY on the repository. Do not edit, create, or delete any file under ${ROOT}. No git commands that change state.
- Put every probe script / probe test you write under your own scratch directory (given below) and run it with
  PYTHONPATH=${ROOT} so "import src.xxx" works. Other agents run in parallel; stay inside your scratch directory.
- Prefer evidence over opinion: a behavioral bug claim should come with a command or probe file that demonstrates it.
`

const FINDINGS_SCHEMA = {
  type: 'object',
  properties: {
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string', description: 'dimension prefix + number, e.g. sig-1' },
          title: { type: 'string' },
          severity: { type: 'string', enum: ['critical', 'high', 'medium', 'low'] },
          category: { type: 'string', description: 'bug | wrong-result | crash | data-leakage | test-gap | doc-drift | packaging | robustness | dead-code' },
          file: { type: 'string', description: 'repo-relative path' },
          line: { type: 'integer' },
          problem: { type: 'string', description: 'what is wrong and why it matters, concretely' },
          evidence: { type: 'string', description: 'exact command run + observed output, or probe file path, or quoted code' },
          suggested_fix: { type: 'string' },
          test_idea: { type: 'string', description: 'the regression test that would prove the fix' },
        },
        required: ['id', 'title', 'severity', 'category', 'file', 'problem', 'evidence', 'suggested_fix'],
      },
    },
    notes: { type: 'string', description: 'anything checked and found healthy, or not checked' },
  },
  required: ['findings'],
}

const VERDICTS_SCHEMA = {
  type: 'object',
  properties: {
    verdicts: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          verdict: { type: 'string', enum: ['confirmed', 'refuted', 'unverified'] },
          severity: { type: 'string', enum: ['critical', 'high', 'medium', 'low'], description: 'your corrected severity' },
          how_checked: { type: 'string', description: 'command run and what you observed, or code read' },
          correction: { type: 'string', description: 'if the finding or its suggested fix is partly wrong, the corrected version' },
        },
        required: ['id', 'verdict', 'severity', 'how_checked'],
      },
    },
  },
  required: ['verdicts'],
}

const BACKLOG_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string', description: 'overall project health in 3-6 sentences' },
    groups: {
      type: 'array',
      description: 'fix groups that can be worked in parallel; owned_files must not overlap between groups',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          owned_files: { type: 'array', items: { type: 'string' }, description: 'every repo-relative file this group may edit or create, including test files' },
          tasks: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                id: { type: 'string' },
                title: { type: 'string' },
                severity: { type: 'string', enum: ['critical', 'high', 'medium', 'low'] },
                file: { type: 'string' },
                line: { type: 'integer' },
                problem: { type: 'string' },
                fix: { type: 'string', description: 'the concrete minimal change' },
                test: { type: 'string', description: 'regression test to add, and in which owned test file' },
                evidence: { type: 'string' },
              },
              required: ['id', 'title', 'severity', 'file', 'problem', 'fix', 'test'],
            },
          },
        },
        required: ['name', 'owned_files', 'tasks'],
      },
    },
    deferred: {
      type: 'array',
      items: {
        type: 'object',
        properties: { id: { type: 'string' }, title: { type: 'string' }, reason: { type: 'string' } },
        required: ['title', 'reason'],
      },
    },
  },
  required: ['summary', 'groups', 'deferred'],
}

const DIMENSIONS = [
  {
    key: 'sig',
    label: 'signal pipeline',
    focus: `Correctness and robustness of the signal pipeline: src/record.py, src/segment.py, src/segment2.py,
src/detector.py, src/features.py, src/prepare.py, src/synth.py, src/config.py.
Look for: off-by-one / window-boundary errors, sample-rate assumptions, stereo vs mono handling, empty or very short
or silent audio, NaN/inf from normalisation (divide by zero), dtype problems, inconsistent parameters between
segment.py and segment2.py or between training-time and predict-time feature extraction, config values that are
defined but ignored (or hard-coded duplicates of config), resource leaks in recording, non-determinism.
Exercise the functions with synthetic numpy audio in probe scripts — do not only read.`,
  },
  {
    key: 'ml',
    label: 'ML and decoding',
    focus: `Correctness of the ML and decoding layer: src/train.py, src/evaluate.py, src/ensemble.py, src/predict.py,
src/compare.py, src/decode.py, src/lexdecode.py, src/text.py.
Look for: train/test leakage (augmentation or scaling fitted before the split, same session in both sides), metric
computation errors, label-order / classes_ misalignment when combining probabilities across models in an ensemble,
log(0) and underflow in decoding, beam-search / Viterbi / lexicon-decoding logic errors, wrong handling of the
"none"/space/unknown classes, model files loaded with mismatched feature kind, edge cases (empty sequence, single
key, word not in lexicon, lexicon file missing or empty). src/lexdecode.py and the predict/compare changes are new
and uncommitted — review them line by line and probe them with small hand-built probability matrices where the right
answer is known.`,
  },
  {
    key: 'cli',
    label: 'CLI, docs, packaging',
    focus: `The user-facing surface and project hygiene: src/cli.py, README.md, pyproject.toml, pytest.ini,
requirements.txt, .gitignore, scripts/ (demo.py, verify.sh), examples/make_sample.py, reports/experiments.md.
Look for: CLI subcommands/flags that crash, are unreachable, or have wrong defaults or bad error messages (actually
run "${PY} -m src.cli --help" and every subcommand's --help, and run cheap subcommands end to end on tiny synthetic
or example data written to your scratch directory); README commands and flags that do not match the real CLI
(doc drift — check every command in the README against argparse); duplicated/conflicting config (pytest settings exist
in both pyproject.toml and pytest.ini); dependencies imported but missing from requirements.txt or pinned
incompatibly with what is installed; missing dependency declaration in pyproject; a stray ".ven" directory next to
".venv" that is not gitignored; scripts that reference files or commands that no longer exist.`,
  },
  {
    key: 'test',
    label: 'testing',
    focus: `Test-suite quality and untested behaviour. tests/ has files for compare, detector, e2e, features, lexdecode,
prepare, record, segment, text, train — and none for decode.py (359 lines), ensemble.py, evaluate.py, predict.py,
segment2.py, synth.py or cli.py.
Do all of this:
1. Run the full suite verbosely and with warnings shown; report failures, flaky tests (run it 3 times), slow tests,
   and warnings that signal real upcoming breakage (e.g. deprecated sklearn / stdlib APIs).
2. Measure line coverage per module if coverage or pytest-cov is importable in the venv; otherwise use
   "${PY} -m trace --count" or careful reading to say which functions are never exercised.
3. Judge existing tests: assertions too weak to catch a regression, tests that pass vacuously, tests depending on
   local gitignored data/ or models/ (would fail on a clean clone), missing fixtures, order dependence.
4. WRITE NEW PROBE TESTS in your scratch directory (pytest files, importing src.*) for the untested modules and for
   edge cases of tested ones: empty input, silence, one keystroke, one class, mismatched lengths, unknown characters.
   Run them. Every probe that fails because of a real defect in src/ is a finding (category bug/crash/wrong-result)
   — put the probe file path and the failing output in evidence. Probes that pass are valuable too: list them in
   notes with their path so they can be promoted into tests/ later, and raise a test-gap finding per untested module
   naming the probe file that would close it.`,
  },
]

const finderPrompt = d => `You are auditing one dimension of a Python project. Be thorough and concrete.
${CONTEXT}
Your scratch directory: ${SCRATCH}/${d.key} (create it).

YOUR DIMENSION — ${d.label}:
${d.focus}

Report up to 12 findings, ranked by real impact, with ids "${d.key}-1", "${d.key}-2", ... Each finding must be
specific enough that another engineer can fix it without re-investigating: file, line, what is wrong, the evidence
(command + observed output or probe path), a minimal suggested fix, and the regression test that would prove it.
Do not report style nits, missing type hints, missing docstrings, or speculative "could be cleaner" refactors.
Do not pad: if you find 3 real problems, report 3. Severity guide: critical = silently wrong results or data loss in
the main path; high = crash or wrong result in a plausible use; medium = edge-case failure, misleading docs, real test
gap on important logic; low = minor.`

const verifierPrompt = (d, findings) => `You are an adversarial verifier. Another engineer audited the "${d.label}"
dimension of a Python project and reported the findings below. Your job is to try to REFUTE each one.
${CONTEXT}
Your scratch directory: ${SCRATCH}/verify-${d.key} (create it). The finder's probes, if any, are under ${SCRATCH}/${d.key}.

For each finding:
- Behavioural claims (bug, crash, wrong-result, data-leakage, robustness): reproduce it yourself by running code — rerun
  the finder's probe AND read the probe to make sure it tests what it claims (a probe that misuses the API proves
  nothing). If you cannot make it fail, the verdict is "refuted" (you showed it works) or "unverified" (you could not
  tell). Check whether the scenario is reachable from real callers, and say so if it is purely theoretical.
- Static claims (doc-drift, packaging, test-gap, dead-code): confirm by reading the exact files and running the exact
  command the docs claim.
- Also sanity-check the suggested fix: would it actually fix the problem without breaking callers or existing tests?
  Put any correction in "correction".
- Re-rate severity honestly; findings are often over-rated.
Return exactly one verdict per finding id. Do not add new findings.

FINDINGS:
${JSON.stringify(findings, null, 1)}`

const perDimension = await pipeline(
  DIMENSIONS,
  d => agent(finderPrompt(d), { label: `audit:${d.key}`, phase: 'Audit', schema: FINDINGS_SCHEMA, model: MODEL }),
  (found, d) => {
    const findings = (found && found.findings) || []
    if (!findings.length) return { key: d.key, findings: [], verdicts: [], notes: found && found.notes }
    return agent(verifierPrompt(d, findings), { label: `verify:${d.key}`, phase: 'Verify', schema: VERDICTS_SCHEMA, model: MODEL })
      .then(v => ({ key: d.key, findings, verdicts: (v && v.verdicts) || [], notes: found.notes }),
            e => ({ key: d.key, findings, verdicts: [], notes: found.notes, verifyError: String(e && e.message) }))
  },
)

const confirmed = [], unverified = [], refuted = [], notes = []
DIMENSIONS.forEach((d, i) => {
  const r = perDimension[i]
  if (!r) { log(`dimension ${d.key}: finder failed — NOT covered`); return }
  if (r.verifyError) log(`dimension ${d.key}: verifier failed (${r.verifyError}) — its findings are unverified`)
  if (r.notes) notes.push({ dimension: d.key, notes: r.notes })
  const byId = {}
  r.verdicts.forEach(v => { byId[v.id] = v })
  r.findings.forEach(f => {
    const v = byId[f.id]
    if (!v || v.verdict === 'unverified') unverified.push({ ...f, verification: v ? v.how_checked : 'no verdict returned' })
    else if (v.verdict === 'refuted') refuted.push({ id: f.id, title: f.title, why: v.how_checked })
    else confirmed.push({ ...f, severity: v.severity || f.severity, verification: v.how_checked, correction: v.correction })
  })
})
log(`findings: ${confirmed.length} confirmed, ${unverified.length} unverified, ${refuted.length} refuted`)

phase('Backlog')
const backlog = await agent(`You are turning a verified audit into a fix backlog for a Python project.
${CONTEXT}
(You are read-only too; you may read the repo to resolve doubts, but write nothing.)

Input: CONFIRMED findings (each reproduced by an independent verifier; where "correction" is present it overrides the
original suggested fix), UNVERIFIED findings (could not be reproduced), and the finders' NOTES (including scratch
probe tests that pass and could be promoted into tests/).

Produce:
1. summary — honest overall health.
2. groups — the work to do, organised for parallel fixing by separate engineers who share one working tree:
   - Merge duplicate findings that share a root cause into one task (keep all the ids in the task id, e.g. "sig-2+test-4").
   - At most 4 groups. Every file that a group will edit or create (source AND test files) goes in its owned_files,
     and NO file may appear in two groups. If two tasks need the same file they belong to the same group. Prefer
     splitting along module boundaries (e.g. signal pipeline / ML+decoding / CLI+docs+packaging).
   - New regression tests go into the existing tests/test_<module>.py of an owned module, or a new
     tests/test_<module>.py that the group owns.
   - Inside a group, order tasks by severity then by cost. Each task states the concrete minimal fix and the regression
     test that proves it, plus the evidence/probe path so the fixer does not re-investigate.
   - Include test-gap tasks only where they protect important logic (decoding, ensemble, predict); say which scratch
     probe file to promote.
3. deferred — everything you leave out, each with a reason: unverified findings, low-value nits, changes that need a
   product decision from the owner, anything that would require retraining models or touching data/.
Be economical: a fix that is not worth an engineer's time goes to deferred, not into a group.

CONFIRMED:
${JSON.stringify(confirmed, null, 1)}

UNVERIFIED:
${JSON.stringify(unverified, null, 1)}

NOTES:
${JSON.stringify(notes, null, 1)}`, { label: 'backlog', phase: 'Backlog', schema: BACKLOG_SCHEMA, model: MODEL })

const owner = {}, overlaps = []
;((backlog && backlog.groups) || []).forEach(g => g.owned_files.forEach(f => {
  if (owner[f] && owner[f] !== g.name) overlaps.push(`${f}: ${owner[f]} / ${g.name}`)
  owner[f] = g.name
}))
if (overlaps.length) log(`WARNING: owned_files overlap between groups: ${overlaps.join('; ')}`)

return { backlog, overlaps, counts: { confirmed: confirmed.length, unverified: unverified.length, refuted: refuted.length }, refuted, unverified }
