# Bundled interface fonts

Bricolage Grotesque (headings and headline numbers), Inter Tight (interface) and JetBrains Mono (logs and file names), Latin and Latin Extended subsets. The files are unmodified variable fonts from Google Fonts under the SIL Open Font License 1.1. `sources.json` records each upstream URL, SHA-256 and length; the three `*-OFL.txt` files carry the licence terms.

Vite bundles them from `src/styles.css`. The app loads no font from the network; the Tauri content security policy allows only `'self'` and `data:` for fonts.
