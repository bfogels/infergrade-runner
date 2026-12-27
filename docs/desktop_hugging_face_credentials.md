# Hugging Face credentials on Runner

Settings offers a password input for a Hugging Face personal access token,
verified directly against HTTPS Hugging Face without following redirects. The
token is stored under a separate OS credential-store entry; it never goes to
InferGrade Hub, a profile file, native response, or log. Native save/clear share
a generation fence so a late sign-in cannot undo removal. Browser input clears
before invocation and save/remove returns focus to the section heading.

Environment credentials retain precedence. The native listener injects a saved
token only when no existing HF environment credential is present. An unavailable
or invalid optional HF store does not block public/cached models; it emits a
sanitized warning. Settings reports credential-store errors explicitly. Changes
take effect at the next listener start; existing jobs retain their environment.

Python additionally reads a bounded regular personal-access-token file from
HF_TOKEN_PATH, HF_HOME/token, or the documented XDG/default Hugging Face home.
It does not modify that file. Removing Runner's saved token does not sign out
the CLI or unset an inherited environment token. Gated models still require
accepting their license and granting access on Hugging Face.

Artifact downloads, sibling lookup and readiness probes share a redirect policy:
only exact HTTPS huggingface.co:443 keeps Authorization; public HTTPS CDNs
receive no credential, and HTTPS downgrades are rejected. Curl fallbacks disable
user configuration first and retain HTTPS-only redirects without location-trusted.
The supervisor also redacts HF token-shaped output from child-resolved login files.

References: [HF environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables),
[HF access tokens](https://huggingface.co/docs/hub/security-tokens),
[curl redirect/header behavior](https://curl.se/docs/manpage.html).
