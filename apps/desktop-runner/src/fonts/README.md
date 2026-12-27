# Bundled interface fonts

Bricolage Grotesque (the page heading and the brand), Inter Tight (the interface) and JetBrains Mono (logs), Latin and Latin Extended subsets. The files are unmodified variable fonts from Google Fonts under the SIL Open Font License 1.1. `sources.json` records each upstream URL, SHA-256 and length.

The three licence texts are in `../../public/font-licenses/`. Vite copies that folder into the build as it is, so the packaged app carries the licence terms beside the fonts.

Vite bundles the fonts from `src/styles.css`. The app loads no font from the network: the Tauri content security policy's `font-src` allows the app's own origin (`'self'`, `tauri:`, `https://tauri.localhost`) and `data:`, and no remote host.
