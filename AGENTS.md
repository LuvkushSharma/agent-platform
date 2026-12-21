# Repository guidance

- This repository owns the customer-facing API, identity boundary, tenant context, and orchestration across internal services.
- Never expose internal service credentials in a response or browser bundle.
- Resolve tenant identity from authenticated user context on the server; never trust a tenant supplied by the browser.
- Keep `workflow-management-service` private and call it through this API.
- Keep local demo authentication explicitly local-only. Do not use it as production authentication.
- Explain new platform concepts in plain language; the owner is learning agents and Temporal from the beginning.
- At completed milestones, review the diff, run relevant checks, commit with a Conventional Commit message, and push to `main`.
