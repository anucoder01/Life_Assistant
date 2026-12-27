# Future Implementations

## Completed in the first implementation round

- [x] Edit task title, due date, and priority in the UI.
- [x] Import JSON schedule events into the calendar.
- [x] Show a daily briefing.
- [x] Send browser reminders for tasks due today while the app is open.
- [x] Show document upload processing results and errors.

## Completed in the second implementation round

- [x] Add per-user memory preferences, including saving chats and automatic retention for unpinned memories.
- [x] Add OCR readiness diagnostics for Tesseract.
- [x] Make the minimum retrieval relevance configurable per user.
- [x] Explain retrieved source matches with their relevance score and threshold in the document preview.
- [x] Allow data export to include original uploaded files in a ZIP archive.

## Completed in the third implementation round

- [x] Restore a user's documents, tasks, conversations, memories, and settings from a validated ZIP backup.
- [x] Show SQLite, vector store, OCR, face-profile, and configured LLM provider readiness in Settings.
- [x] Schedule local daily briefing notifications and timed calendar-event reminders while the app is open.

## Remaining priorities

- [ ] Encrypt backup archives and add recovery-key handling.
- [ ] Add tests for session expiry, per-user isolation, uploads/re-indexing, task and memory CRUD, schedule import, reminders, restore, and chat streaming; run them in CI.
- [ ] Strengthen account security with persistent/revocable sessions, login throttling, registration ownership checks, and account recovery.
- [ ] Add calendar event time zones, recurring events, and Google/Outlook sync with conflict handling.
- [ ] Add background jobs for large uploads, per-file progress history, and retry controls.
- [ ] Track retrieval and LLM provider failures and expose weak-evidence controls.
- [ ] Add voice dictation and spoken responses.
- [ ] Connect optional email and cloud-drive sources such as Gmail, Outlook, Drive, and OneDrive.
- [ ] Add recurring routines and habit tracking with completion history and progress summaries.
- [ ] Make the web app installable and improve mobile layouts, keyboard navigation, and accessibility.
- [ ] Add settings for provider/model choice and session status.

## Suggested sequence

1. Encrypt backups and add recovery-key handling.
2. Account recovery and stronger session security.
3. Calendar sync, recurrence, and time-zone handling.
4. Background document processing and retrieval diagnostics.
5. Mobile support, routines, voice, and external-source integrations.
