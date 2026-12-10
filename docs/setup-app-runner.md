# Registering the Mac mini as a GitHub Actions runner

[Back to the setup app](setup-app.md)

The macOS package (`.github/workflows/release.yml`, job `macos`) builds on the project's own
Mac mini, registered as a self-hosted runner of this repository with the labels
`self-hosted`, `macOS`, `ARM64`. Registering it needs a token that only the repository's owner
can make, so this is done by hand, once.

## Before you start

- The repository is public. The release workflow never runs pull requests on this runner
  (setup-app.md, "CI"), but keep the runner to this repository only (not an organization's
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
- A build takes about 3 GB of disk space while it runs (it is removed afterwards) and up to
  six compiles at a time.

## Register

1. On GitHub: the repository > Settings > Actions > Runners > **New self-hosted runner**, macOS,
   ARM64. The page shows the download commands and a `config.sh` command with a one-time
   token (valid for one hour). Do not paste the token anywhere else; it is not needed again.
2. In the runner's account, in a folder such as `~/actions-runner`, run the page's download
   commands, then its `config.sh` command, adding the labels and a name:

   ```sh
   ./config.sh --url https://github.com/andrewrduncan/Regaliant-X --token <the page's token> \
     --name mac-mini --labels macOS,ARM64 --work _work
   ```

   (`self-hosted` and the system's labels are added on their own; the labels above make sure the
   job's `[self-hosted, macOS, ARM64]` matches.)
3. Start it as a service so that it runs after a restart:

   ```sh
   ./svc.sh install
   ./svc.sh start
   ```

4. Check: Settings > Actions > Runners shows `mac-mini` as Idle. Then Actions > Release packages
   > **Run workflow** on `main`: the `macos` job should run on it and leave
   `Regaliant-<version>-macos.dmg` as an artifact.

## Choices

- **Build on every push to main:** set the repository variable `MAC_BUILD_ON_MAIN` to `true`
  (Settings > Secrets and variables > Actions > Variables). Without it the Mac builds only for
  tags and runs by hand.
- **Signing:** packages are signed ad hoc. With a Developer ID Application certificate in the
  runner account's keychain, set `MACOS_SIGN_IDENTITY` for the job (for example as a
  repository variable passed in its `env`) to sign with it; notarization (`xcrun notarytool`)
  then needs an App Store Connect API key stored as a repository secret. Neither is set up yet.

## Remove

`./svc.sh stop && ./svc.sh uninstall`, then `./config.sh remove --token <a removal token from
the Runners page>`, and delete the folder.
