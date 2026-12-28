# Update Runner from the command line

```bash
infergrade update --check      # what is installed, what is published, what an update would do. Changes nothing
infergrade update              # update to the latest release
infergrade update --rollback   # go back to the version that the update replaced
```

In the Mac app the command line is `"/Applications/InferGrade Runner.app/Contents/MacOS/infergrade-sidecar" update`.
0.4.2 and earlier do not have the command.

## What it does for each kind of install

The kind is told from where the command's own files lie and what lies around them. It is never guessed.

| Kind | How it is told | What `update` does |
| --- | --- | --- |
| Linux, from `install.sh` | the files are in `releases/<version>-<sha256>/runner/...` with a launcher in `bin/` | unpacks the new release into its own folder, starts it once, then points the two command links at it |
| Mac app | the files are in an `.app` with Runner's identifier and its command line | unpacks the new app beside the old one, checks it, starts its command line once, then swaps the two |
| Windows app, Linux AppImage or `.deb`, source checkout (also `pip install -e`), Python package | their own marks | changes nothing and says how that kind is updated |
| anything else, such as a container | no mark is found | changes nothing and says so |

On a Mac, `infergrade` in a terminal may be a checkout and not the app. `--check` says which copy it is.

## What is verified

- **Linux: only the checksum.** The archive's SHA-256 is compared with `SHA256SUMS` from the same release, as `install.sh` does.
  That finds a damaged download. It does not find a bad release, because whoever can publish an archive can publish its
  checksum. Trust rests on HTTPS and on GitHub's control of who publishes. Each release also has a GitHub build
  attestation, which this command does not check. To check an archive by hand: `gh attestation verify <file> --repo bfogels/infergrade-runner`.
- **Mac app: Apple's signature.** Besides the checksum, `codesign` must find the new app whole and signed with an Apple
  certificate of the same team as the installed app. Gatekeeper must accept it as notarized. The version must be newer.
  The updater signature (`.sig`) that the app's own window checks is not checked here.
- **Both:** the new copy must start and give the right version before it takes the old one's place.
- **A rollback fetches nothing.** On a Mac the kept app's signature and team are checked again, not its notarization. On Linux the kept release is only started once.

Requests go to this project's releases on github.com and to GitHub's storage for them, and nowhere else. They hold no
version, name or path of yours.

## What it never touches

Pairing (`~/.config/infergrade` and the Keychain), runs, models, downloads and the managed llama.cpp. If a new version
wants another llama.cpp, `infergrade start` sets it up as after an install. System packages are not installed either: if
the new release needs one, it does not start, nothing changes, and `install.sh` is the way.

The release's own notes are shown before the update starts. **Read them: they say if you have to pair again.** Only the
latest release's notes are shown. If you skip versions, read those of the versions between on the releases page.

## While Runner is in use

It refuses while the app is open or any program of this copy runs, such as `infergrade start` or `experimental-worker`. It stops
nothing. It looks again after the download, right before the change. A start in the last moment between is not noticed.

## If it fails or is cut off

The names change in one step of the system's each, so there is always a copy that works. On a Mac the app and the new
copy swap names in a single step. On Linux the two links change one after the other. If it is cut off between them, both
work, and the next `infergrade update` finishes the job. A `.infergrade-update` folder left beside the install is removed by the next run.

macOS may ask whether your terminal may change apps, or refuse it. Then nothing has changed: allow the terminal under
System Settings > Privacy & Security > App Management, or update in the app's window.

## Go back

`--rollback` works as long as the installed version has the command. Earlier versions do not, so this may be a one-way step back:

- **Mac:** the version before is kept as `InferGrade Runner.previous` beside the app, and only that one. A rollback swaps
  them, so doing it twice brings the newer one back. By hand: quit Runner, rename the app to another name without `.app`,
  and rename `InferGrade Runner.previous` to `InferGrade Runner.app`.
- **Linux:** old releases stay in `~/.local/share/infergrade/releases` and are never removed by this command. A second
  rollback goes one more version back. By hand: point `~/.local/bin/infergrade` and `infergrade-runner` at the `bin/` of another release.

`--repair` (Mac only) installs the latest release again when the app has that version already but is damaged. The damaged
copy then becomes the kept one.

## Exit codes

| Code | `update`, `--rollback`, `--repair` | `--check` |
| --- | --- | --- |
| 0 | done | there is an update, and it could be installed now |
| 3 | up to date already | the same |
| 4 | refused, nothing changed | there is an update, but not for this kind of install or not now |
| 5 | failed, nothing changed | the latest release could not be read |
| 6 | putting things back failed too: read the message | |
