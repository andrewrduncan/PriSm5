# Registering the Mac mini as a GitHub Actions runner

[Back to building](building.md)

The macOS package (`.github/workflows/release.yml`, job `macos`) builds on the project's own
Mac mini, registered as a self-hosted runner of this repository with the labels
`self-hosted`, `macOS`, `ARM64`. Registering it needs a token that only the repository's owner
can make, so this is done by hand, once.

## Before you start

- The repository is public. The release workflow never runs pull requests on this runner
  (building.md, "Packages and CI"), but keep the runner to this repository only (not an organization's
  runner group) and keep Settings > Actions > General > **Fork pull request workflows from
  outside collaborators** on "Require approval for all outside collaborators".
- Prefer a separate macOS user account for the runner (System Settings > Users & Groups, a
  standard account, not an administrator). The jobs then cannot read your own files, keys or
  the game dump.
- The build needs Xcode's command line tools (`xcode-select --install`) and Rust with the two
  macOS targets, in that account:

  ```sh
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  ~/.cargo/bin/rustup target add aarch64-apple-darwin x86_64-apple-darwin
  ```

  Python 3 (`python3`, macOS's own) writes the notices.
- A build takes several GB of disk space while it runs (it is removed afterwards) and up to six
  compiles at a time. The job stops with a message when less than 15 GB are free.

## Register

1. On GitHub: the repository > Settings > Actions > Runners > **New self-hosted runner**, macOS,
   ARM64. The page shows the download commands and a `config.sh` command with a one-time
   token (valid for one hour). Do not paste the token anywhere else; it is not needed again.
2. In the runner's account, in a folder such as `~/actions-runner`, run the page's download
   commands, then its `config.sh` command, adding the labels and a name:

   ```sh
   ./config.sh --url https://github.com/andrewrduncan/PriSm5 --token <the page's token> \
     --name mac-mini --labels macOS,ARM64 --work _work
   ```

   (`self-hosted` and the system's labels are added on their own; the labels above make sure the
   job's `[self-hosted, macOS, ARM64]` matches.)
3. Start it as a service so that it runs after a restart:

   ```sh
   ./svc.sh install
   ./svc.sh start
   ```

   The service starts at login but not again after a crash. To have macOS restart it, stop it, add
   this to `~/Library/LaunchAgents/actions.runner.andrewrduncan-PriSm5.mac-mini.plist` and start it:

   ```xml
   <key>KeepAlive</key>
   <dict><key>SuccessfulExit</key><false/></dict>
   <key>ThrottleInterval</key>
   <integer>60</integer>
   ```

4. Check: Settings > Actions > Runners shows `mac-mini` as Idle. Then Actions > Release packages
   > **Run workflow** on `main`: the `macos` job should run on it and leave
   `PriSm5-<version>-macos.dmg` as an artifact.

## Choices

- **Build on every push to main:** set the repository variable `MAC_BUILD_ON_MAIN` to `true`
  (Settings > Secrets and variables > Actions > Variables). Without it the Mac builds only for
  tags and runs by hand.
- **Signing:** a release's package (a v* tag, or a run by hand with a tag) is signed with the
  Developer ID Application identity and notarized, from a keychain kept on the Mac mini only:
  `~/Library/Keychains/prism5-signing.keychain-db`, unlocked by the job with the password in
  `~/.config/prism5-signing/keychain-pass` (mode 600). The keychain holds the identity and the
  `notarytool` profile `prism5-notary` (an app-specific password of the Apple ID). Nothing of it
  is in GitHub. Without that keychain, and for development packages, signing is ad hoc.
  - The certificate (until 2028-01): its key and request were made on the mini
    (`~/.config/prism5-signing/devid.key`, `devid.csr`); the account holder uploads the request
    at developer.apple.com (Developer ID Application, G2 Sub-CA). Renewal: the same with a new
    request; then `security import` the `.cer` into the keychain.
  - The notarization profile, again (in a terminal on the mini, or `ssh -t`):
    `security unlock-keychain ~/Library/Keychains/prism5-signing.keychain-db` then
    `xcrun notarytool store-credentials prism5-notary --apple-id <Apple ID> --team-id 45FSA2UFKC
    --keychain ~/Library/Keychains/prism5-signing.keychain-db`.

## Remove

`./svc.sh stop && ./svc.sh uninstall`, then `./config.sh remove --token <a removal token from
the Runners page>`, and delete the folder.
