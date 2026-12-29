# Reviewing a change

CI answers whether the tests pass. Review answers what they cannot. Read the
change in a fresh session, not in the one that wrote it.

## Look for

1. **An unfinished move.** Find every caller of what changed. Is an old path,
   name or copy still in use? Is new code only a wrapper around the old?
2. **Behavior that changed without being named.** Compare defaults, error cases
   and order of work with the version before.
3. **Tests that cannot fail.** For each new test, name a wrong version of the
   code that it would catch. A test of source text catches very little.
4. **More than was asked.** Could something be deleted, or could code that
   exists do this?

These three have needed the most repairs here:

- **Interrupted and late work.** What happens after a stop, a crash, a second
  start, a reply that arrives late, or a change of account?
- **Claims beyond the evidence.** Unknown, estimated and measured must stay
  distinct. A failed or partial run must never read as a result.
- **Private data on its way out.** Follow tokens, paths and free text into logs,
  error messages, support exports, shared pages and public result bundles.

## How much review

| Change | Before it merges |
| --- | --- |
| Docs, copy, tests alone | Green checks |
| Ordinary code | Green checks and one fresh review |
| Sign-in, tokens, sharing, exports, stored data, contracts, scoring, CI, release | Green checks, a fresh review, and the owner reads the diff |

The author shows proof with the change: test output, and for a page, a
screenshot in Safari and at phone width. Report only problems with a concrete
way to fail. If three rounds have not settled it, stop and reconsider the
approach.
