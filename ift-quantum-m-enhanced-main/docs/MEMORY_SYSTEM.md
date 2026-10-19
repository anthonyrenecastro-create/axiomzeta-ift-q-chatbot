# Memory System

## Storage model

- Active context: all recent session messages, stored in SQLite and scoped by both session and user.
- Persistent semantic memory: user turns explicitly saved while the session's memory checkbox is enabled. Items include a source-message foreign key, source role, confidence, session, user, and timestamp.
- Consolidated summaries: not implemented.
- Vector index: not implemented. Current search is user-scoped lexical term matching; the deterministic context router then ranks retrieved items.

Memory is retrieved before response generation and is labeled as potentially uncertain evidence. Duplicate message IDs are prevented by unique provenance constraints. Users can correct or delete individual memory entries, delete sessions, and disable future persistent saving. Disabling persistent memory does not delete earlier saved memories; delete them explicitly using the memory API.

`ChatStore` uses SQLite and cascades session deletion to messages and memory. The API's default user is a single local identity. Configure `AXIOM_API_TOKEN` for bearer protection; multi-user authentication and PostgreSQL migrations/adapter are not implemented. Treat the SQLite file as sensitive user data and protect backups and host permissions.