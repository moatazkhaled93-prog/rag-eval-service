# Engineering Onboarding Guide

Welcome to the platform engineering team. This guide covers your first two weeks.

## Day one

Your manager will send calendar invites for the week. You will receive a laptop with full-disk
encryption already enabled; do not disable it. Your first task is to complete the security
awareness training in the learning portal, which takes about 45 minutes and must be finished
before you are granted production access.

## Accounts and access

Request access to GitHub, the CI system and the cloud console through the access portal. Access
requests are approved by your team lead and typically take less than one business day. Production
database access is granted only after the first 30 days and requires a separate request with a
written justification.

## Your buddy

Every new engineer is paired with an onboarding buddy for the first month. Your buddy is your first
point of contact for questions about tooling, code conventions and team rituals. Buddies are
expected to spend about two hours per week with you during the first four weeks.

## Local development setup

Clone the `platform` monorepo and run `make bootstrap`. The bootstrap script installs language
toolchains, pre-commit hooks and the local Docker compose stack. A full bootstrap takes roughly
20 minutes on a fresh machine. If it fails, check the `#eng-help` channel before debugging alone.

## Team rituals

- Daily standup at 10:00 local time, capped at 15 minutes.
- Sprint planning every second Monday.
- Retrospective on the last Friday of each sprint.
- Architecture review board meets on Wednesdays; anyone can submit a design document.

## First pull request

Aim to ship a small, real change in your first week. Good candidates are labelled
`good-first-issue` in the issue tracker. Every pull request needs at least one approving review
and a green CI run before it can be merged.
