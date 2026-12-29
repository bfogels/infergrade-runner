# Update Runner from the command line

```bash
infergrade update --check                    # what is installed, what is published, what an update would do. Changes nothing
infergrade update --accept-checksum-only     # Linux: update to the latest release
infergrade update --rollback                 # Linux: go back to the version that the update replaced
```

0.4.2 and earlier do not have the command.

## What it does for each kind of install

The kind is told from where the command's own files lie and what lies around them. It is never guessed.

| Kind | How it is told | What `update` does |
| --- | --- | --- |
| Linux, from `install.sh` | the files are in `releases/<version>-<sha256>/runner/...` with a launcher in `bin/` | unpacks the new release into its own folder, starts it once, then points the two command links at it |
| Mac app | the files are in an `.app` with Runner's identifier and its command line | changes nothing and points to the app's own updater |
| Windows app, Linux AppImage or `.deb`, source checkout (also `pip install -e`), Python package | their own marks | changes nothing and says how that kind is updated |
| anything else, such as a container | no mark is found | changes nothing and says so |

`--check` gives the installed and the latest version for every kind. On a Mac, `infergrade` in a terminal may be a checkout and not the app; it says which.

## The Mac app

Open the app and choose **Check for updates** in its settings. That updater checks the release's signature, which this command
cannot do yet, so `update` and `--rollback` change nothing here. To go back to a version, or to install one again, quit the app and
install that version's `.dmg` from the [releases page](https://github.com/bfogels/infergrade-runner/releases).

The rest of this page is about the Linux install.

## What is verified

- **Only a checksum.** The release is not signed. The archive's SHA-256 is compared with `SHA256SUMS` from the same release, as
  `install.sh` does. That finds a damaged download, not a bad release, because whoever can publish an archive can publish its
  checksum. So nothing is fetched or started unless you accept that with `--accept-checksum-only`. Each release also has a GitHub build
  attestation, which this command does not check. To check an archive by hand: `gh attestation verify <file> --repo bfogels/infergrade-runner`.
- The new release must start and give the right version before the commands lead to it.
- A release folder that is here already is compared file by file with the archive, which is fetched again. Python's caches (`__pycache__`) are not compared.
- A rollback fetches nothing. The earlier release must hold the same files as when it was replaced.

Requests go to this project's releases on github.com and to GitHub's storage for them, and nowhere else. They hold no
version, name or path of yours.

## What it never touches

Pairing (`~/.config/infergrade`), runs, models, downloads and the managed llama.cpp. If a new version wants another
llama.cpp, `infergrade start` sets it up as after an install. System packages are not installed either: if the new release
needs one, it does not start, the installed version stays, and `install.sh` is the way.

The release's own notes are shown before the update starts. **Read them: they say if you have to pair again.** Only the
latest release's notes are shown. If you skip versions, read those of the versions between on the releases page.

## While Runner is in use

It refuses while any program of this copy runs, such as `infergrade start` or `experimental-worker`. It stops nothing. It looks
again after the download, right before the change. A start in the last moment between is not noticed.

## If it fails or is cut off

The two links change one after the other, each in one step of the system's, and the release of before stays whole. So both
commands work at any moment. If it is cut off between them, the same command again finishes the job. It needs a disk that can
swap two names in one step. Some network drives cannot; then nothing changes.

It removes only what the same run made, and the two links that it replaced. Before it removes an object it checks that it is
still the same one. What else can stay:

- `.infergrade-update.lock` in the install folder, always. It is empty and keeps two updates apart.
- The new release's folder, if the update fails after unpacking. It is not in use, and the message names it. The next update compares it and uses it.
- Folders `.infergrade-update-` with letters behind it, in the install folder or beside the commands, after an update that was cut off or ended
  with exit code 6. They are never removed for you. Look into them, and remove them if you do not need them.

**Exit code 6** means that somebody changed a command during the update, or that a link could not be put back. Then nothing at all is
removed. The message says where the link of before and both releases are.

## Go back

Old releases stay in `~/.local/share/infergrade/releases` and are never removed by this command. `--rollback` uses the one that the
last update replaced; a second rollback goes one more version back. It works only after an update by this command, and only as
long as the installed version has the command. By hand: point `~/.local/bin/infergrade` and `infergrade-runner` at the files of the same name in the `bin/` of another release.

## Exit codes

| Code | `update`, `--rollback` | `--check` |
| --- | --- | --- |
| 0 | done | there is an update, and it could be installed now |
| 3 | up to date already | the same |
| 4 | refused, the installed version stays | there is an update, but not for this kind of install or not now |
| 5 | failed, the installed version stays | the latest release could not be read |
| 6 | putting things back failed too: read the message | |
