# Migration: v2.7.1 to v2.8.0

What to do when the `integration` branch is released and deployed on the existing cluster.
One-time: delete this file once it is done.

## What changes

| Change | Commits | Action |
|--------|---------|--------|
| The API, dashboard and labelling UI connect as `dsview` instead of `postgres` / `dsview_ro`. The labelling UI can save labels again. | `ded10f0`, `b935d21` | Create the user ([step 3](#3-create-the-dsview-user)) |
| Daily database backup to S3 | `07b9837` | S3 key and new CronJob ([steps 1 and 2](#1-add-the-new-secret-keys)) |
| `dsview restore-db` is atomic and restores the users' grants | `1050999` | None. It now also needs `psql`, and must run from the repository root. |
| SQLite development environment; `VAULT_PATH`, `LOGFIRE_SEND_TO_LOGFIRE` and an empty `VAULT_REPOSITORY` are taken into account | `6f7010d` | None on the cluster. Check your local `.env` ([below](#local-environments)). |

The database schema doesn't change: there is no need to run `init_db`.

Applying the manifests also brings a change that was already on `main` but never applied: the
weekly digest moves from 11:30 to **13:30 UTC**.

## Before you start

Merge `integration` into `main`, then release v2.8.0 (steps 1 and 2 of
[Release a new version](deployment.md#4-release-a-new-version)) and wait for the images. Run the
rest from the repository root, on the released version:

```bash
NS=user-tdurouchoux
```

Follow the order below: the new pods can't start without the new secret key, nor connect
without the `dsview` user.

## 1. Add the new secret keys

Create a MinIO access key **without expiry**, restricted with the policy in
`kubernetes/backup_s3_policy.json`. Then add the three missing keys, which leaves the others
untouched:

```bash
RW_PASSWORD=$(openssl rand -hex 24)
BACKUP_KEY_ID='<access key>'
BACKUP_SECRET='<secret key>'

kubectl patch secret dsview-secret -n "$NS" --type merge -p "{\"stringData\": {
  \"POSTGRES_READWRITE_PASSWORD\": \"$RW_PASSWORD\",
  \"AWS_ACCESS_KEY_ID\": \"$BACKUP_KEY_ID\",
  \"AWS_SECRET_ACCESS_KEY\": \"$BACKUP_SECRET\"}}"
```

If you keep a `.env` file to recreate the secret, add the same values to it.

## 2. Deploy the backup and run it once

It doesn't depend on the other changes, and gives you a backup before you touch the rest:

```bash
kubectl apply -n "$NS" -f kubernetes/dsview_backup_cronjob.yaml
kubectl create job -n "$NS" --from=cronjob/dsview-backup dsview-backup-manual
kubectl wait -n "$NS" --for=condition=complete --timeout=5m job/dsview-backup-manual
kubectl logs -n "$NS" job/dsview-backup-manual --all-containers
```

Check that the dump is there with your own S3 credentials, then delete the job:

```bash
aws s3 ls s3://tdurouchoux/dsview/backups/
kubectl delete job -n "$NS" dsview-backup-manual
```

## 3. Create the `dsview` user

Define the `create_user` function of the deployment guide
([3.3](deployment.md#33-create-the-database-users)), then run only:

```bash
create_user create_dsview_user.sql rw_user_password POSTGRES_READWRITE_PASSWORD
```

`dsview_ro` already exists and doesn't change.

## 4. Apply the manifests

```bash
kubectl apply -n "$NS" -f kubernetes/dsview_deployment.yaml \
  -f kubernetes/dsview_digest_cronjob.yaml
kubectl rollout restart deployment -n "$NS" dsview-mcp

for name in api dashboard labels mcp; do
  kubectl rollout status deployment -n "$NS" "dsview-$name"
done
```

The MCP server needs an explicit restart to get the new image, because its manifest doesn't
change.

## 5. Verify

1. `https://dsview-ingest.lab.sspcloud.fr/health` returns `"database":"connected"`.
2. Ingest a content, open the dashboard, and save a label in the labelling UI.
3. No application connects as `postgres` any more. Expect only `dsview` and `dsview_ro`:
   ```bash
   kubectl exec -n "$NS" dsview-postgres-0 -- psql -U postgres -d defaultdb -c \
     "SELECT usename, client_addr, count(*) FROM pg_stat_activity
      WHERE client_addr IS NOT NULL GROUP BY 1, 2"
   ```

## Roll back

The `postgres` password and the data are unchanged, so going back to the previous
configuration is enough. The extra user, secret keys and backup CronJob can stay.

```bash
kubectl rollout undo deployment -n "$NS" dsview-api dsview-dashboard dsview-labels
```

This doesn't restore the previous images, which are also tagged `:latest`. To do so, set
`image:` to `:v2.7.1` in the manifests.

## After the migration

### Commands that need `postgres`

`dsview` can't create or drop tables. These commands do, so they fail with a permission error
if you run them in the API pod without overriding its user: `init-db`, `retry-failed`,
`reset-db`, `reset-labelling`. Run them as `postgres`, with the same `env` override as in
[3.2](deployment.md#32-create-the-tables).

### Local environments

Some variables that used to be ignored now have an effect. Check your `.env` and your shell:

| Variable | New behaviour |
|----------|---------------|
| `LOGFIRE_SEND_TO_LOGFIRE` | `false` now disables Logfire. The old `.env.example` contained it: remove the line to keep your traces. |
| `LOGFIRE_ENVIRONMENT` | Set it to `development`, to tell your traces apart from production. |
| `VAULT_PATH` | Now used as the vault location. Check that it points to the right directory. |
| `VAULT_REPOSITORY` | When empty, nothing is pulled or pushed. |
| `SQLITE_DIR` | When set, a local SQLite database replaces PostgreSQL. Leave it unset to work on the production database. |

See [Development environment](development.md) for the full setup.
