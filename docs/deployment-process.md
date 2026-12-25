# Deployment Process

How code travels from a merged pull request to production at Northwind.

## Environments

There are three long-lived environments: `dev`, `staging` and `production`. Every merge to the
`main` branch deploys automatically to `dev`. Promotion to `staging` happens automatically once
the integration test suite passes in `dev`, usually within 20 minutes of the merge.

## Production releases

Production deploys are triggered manually by the release captain through the deploy tool.
Releases go out on Tuesdays and Thursdays between 10:00 and 14:00 UTC. No production deploys are
allowed on Fridays or on the day before a public holiday, except for emergency hotfixes approved
by an engineering manager.

## Rollout strategy

Production uses a canary rollout: the new version first receives 5 percent of traffic for 15
minutes. If the error rate stays below 0.5 percent and p99 latency does not regress by more than
10 percent, the rollout proceeds to 50 percent and then to 100 percent. Any guardrail breach
triggers an automatic rollback to the previous version.

## Database migrations

Migrations must be backwards compatible with the previous application version, because the old
and new versions run side by side during the canary. Destructive changes (dropping a column or
table) are split into two releases: first stop using the column, then drop it in a later release.

## Hotfixes

A hotfix branch is cut from the latest production tag, not from `main`. Hotfixes still require
one approving review and a passing CI run, but may skip the staging soak time.
