# Data Retention and Backup Policy

This policy describes how long Northwind keeps different categories of data and how backups are
made and tested. It is sample content for demonstration purposes.

## Retention periods

- Application logs are kept for 30 days in hot storage and 12 months in cold storage.
- Audit logs (who did what, when) are retained for 7 years and are immutable.
- Customer account data is retained for the life of the account plus 90 days after deletion.
- Analytics events are aggregated after 13 months and the raw events are discarded.
- Support tickets are kept for 3 years after they are closed.

## Backups

The primary PostgreSQL database takes a full snapshot every 24 hours and ships write-ahead logs
continuously, which allows point-in-time recovery to any second within the last 14 days. Snapshots
are copied to a second region within one hour of creation. Object storage buckets use versioning
with a 30-day retention of deleted objects.

## Restore testing

A restore drill is performed on the first Tuesday of every month. The drill restores the most
recent snapshot into an isolated environment and runs the integrity check suite. The documented
recovery time objective (RTO) is 2 hours and the recovery point objective (RPO) is 5 minutes.

## Deletion requests

Customers can request deletion of their personal data through the privacy portal. Requests are
fulfilled within 30 days. Data in backups is purged when the backup itself expires, which is at
most 14 days after the deletion request is processed.

## Encryption

All backups are encrypted at rest with AES-256 using keys managed by the cloud KMS. Keys are
rotated annually.
