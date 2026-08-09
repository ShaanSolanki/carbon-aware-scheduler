/**
 * Fails if the committed API client is stale (T5.4).
 *
 * `npm run api:check` regenerates the client from `openapi.json` into a temporary file and
 * compares it with the one in the tree. A difference means someone changed a response shape
 * and did not regenerate — at which point the dashboard's types describe an API that no
 * longer exists, and TypeScript will confidently agree with them.
 *
 * That is the failure this whole generated-client arrangement exists to prevent, so it is
 * worth a check that runs in CI rather than a note in a README.
 */

import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const COMMITTED = 'src/api/schema.d.ts'

const scratch = mkdtempSync(join(tmpdir(), 'cas-api-'))
const generated = join(scratch, 'schema.d.ts')

try {
  // Node runs the generator's JS entrypoint directly. Two wrong turns were taken getting
  // here, and both are worth recording because they are the usual ones:
  //
  //   `npx` with `shell: true` → Node's DEP0190. Shell args are concatenated rather than
  //       escaped, so any path containing a space is split — the common case on Windows.
  //   `node_modules/.bin/*.cmd` without a shell → EINVAL. Since Node's CVE-2024-27980 fix,
  //       `.cmd` and `.bat` *require* a shell, which puts you straight back to the first
  //       problem.
  //
  // `process.execPath` plus the package's own entrypoint sidesteps both, works identically
  // under git-bash, PowerShell and a Linux runner, and guarantees the check uses the exact
  // generator version `npm run api` did.
  const cli = join('node_modules', 'openapi-typescript', 'bin', 'cli.js')
  execFileSync(process.execPath, [cli, './openapi.json', '-o', generated], { stdio: 'pipe' })

  // Line endings are normalised before comparing: git may check the file out with CRLF on
  // Windows while the generator always writes LF, and failing on that would make the check
  // permanently red on one platform for no real reason.
  const normalise = (text) => text.replace(/\r\n/g, '\n').trimEnd()
  const committed = normalise(readFileSync(COMMITTED, 'utf8'))
  const fresh = normalise(readFileSync(generated, 'utf8'))

  if (committed !== fresh) {
    console.error(
      `${COMMITTED} is out of date with openapi.json.\n` +
        'The dashboard would be typed against an API that no longer exists.\n' +
        'Run:  npm run api',
    )
    process.exit(1)
  }

  console.log(`${COMMITTED} is current.`)
} finally {
  rmSync(scratch, { recursive: true, force: true })
}
