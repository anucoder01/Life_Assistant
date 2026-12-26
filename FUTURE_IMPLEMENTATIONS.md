# Future Implementations

The first five improvements are now in the app: task editing, JSON schedule events in the calendar, a daily briefing, browser reminders for tasks due today, and visible document-ingestion status. The existing memory edit/pin/delete controls are now reachable from the sidebar.

## Next priorities

- Add tests for session expiry, per-user isolation, uploads/re-indexing, task and memory CRUD, schedule import, reminders, and chat streaming; run them in CI.
- Add encrypted backups and a restore flow, retention controls, and an option to include uploaded files in exports.
- Strengthen account security with persistent/revocable sessions, login throttling, registration ownership checks, and account recovery.
- Add calendar event time zones, recurring events, and Google/Outlook sync with conflict handling.
- Improve document processing with background jobs for large files, OCR readiness checks, per-file progress history, retry controls, and clearer extraction diagnostics.
- Improve retrieval quality with configurable relevance thresholds, source explanations, weak-evidence controls, and provider/retrieval diagnostics.
- Add a daily briefing schedule and reminders for calendar events, with configurable lead time and notification preferences.
- Add voice dictation and spoken responses.
- Connect optional email and cloud-drive sources such as Gmail, Outlook, Drive, and OneDrive.
- Add recurring routines and habit tracking with completion history and progress summaries.
- Make the web app installable and improve mobile layouts, keyboard navigation, and accessibility.
- Add settings for provider/model selection, OCR readiness, session state, and memory preferences.
- Add operational health details for SQLite, ChromaDB, face authentication, and configured LLM providers.

## Suggested sequence

1. Backups and account recovery.
2. Calendar sync, recurrence, and time-zone handling.
3. Background document processing and OCR diagnostics.
4. Retrieval explanations and quality controls.
5. Mobile notifications, routines, and optional voice or external-source integrations.
