# Incident Response Runbook

This runbook defines how the on-call engineer handles production incidents.

## Severity levels

- **SEV1**: full outage or data loss affecting all customers. Response target: 15 minutes.
- **SEV2**: major feature degraded for many customers. Response target: 30 minutes.
- **SEV3**: minor degradation or single-customer impact. Response target: next business day.

Severity is assigned by the on-call engineer at the time of triage and can be changed later by
the incident commander.

## Declaring an incident

Run `/incident declare` in the chat tool. The bot creates a dedicated channel named
`inc-<date>-<short-title>`, pages the on-call engineer and opens a tracking ticket. For SEV1 and
SEV2 incidents the bot also pages the engineering manager on duty.

## Roles

The **incident commander** coordinates the response and owns communication. The commander does
not debug. The **communications lead** posts status updates to the public status page every 30
minutes for SEV1 and every hour for SEV2. **Responders** investigate and apply fixes.

## Mitigation first

Prefer rolling back the most recent deploy over debugging forward. A rollback through the deploy
tool takes about four minutes. Feature flags can be disabled instantly from the admin console.
Never run manual SQL against production during an incident without a second engineer reviewing
the statement.

## After the incident

A blameless post-mortem document is due within five business days of resolution for every SEV1
and SEV2 incident. The post-mortem must include a timeline, the root cause, customer impact and
at least one tracked action item. Action items are reviewed in the weekly reliability meeting.
