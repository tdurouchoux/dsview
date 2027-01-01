# DSView Deployment Guide

DSView runs on Kubernetes and is deployed **manually** with `kubectl`. GitHub Actions
only builds and publishes the Docker images.

## Components

| Component  | Image              | Kind        | Database user | Public URL |
|------------|--------------------|-------------|---------------|------------|
| Ingest API | `dsview-api`       | Deployment  | `dsview`      | `https://dsview-ingest.$ZONE` (basic auth) |
| Dashboard  | `dsview-dashboard` | Deployment  | `dsview`      | `https://dsview-dashboard.$ZONE` (basic auth) |
| Labelling  | `dsview-labels`    | Deployment  | `dsview`      | `https://dsview-labels.$ZONE` (basic auth) |
| MCP server | `dsview-mcp`       | Deployment  | `dsview_ro`   | `https://dsview-mcp.$ZONE/mcp` (basic auth) |
| Digest     | `dsview-digest`    | CronJob, Mon 13:30 UTC | `dsview_ro` | — |
| Backup     | `postgres`, `aws-cli` | CronJob, daily 02:30 UTC | `postgres` | — |
| PostgreSQL | `postgres:15-alpine` | StatefulSet, 10 Gi PVC | — | — |

`dsview` can read and write data but not change the schema, `dsview_ro` can only read.
The `postgres` superuser is reserved for admin tasks: initialisation, backup, restore.

## Target environment

The commands below use these variables:

```bash
NS=user-tdurouchoux
ZONE=lab.sspcloud.fr
```

The manifests in `kubernetes/` are written for this environment. To deploy elsewhere, change:

| Setting | Where |
|---------|-------|
| Namespace, hosts, ingress class | The four Ingresses of `dsview_deployment.yaml` |
| Storage class | PVC of `dsview_deployment.yaml` (cluster default if unset) |
| Image registry | `image:` of the Deployments and the digest CronJob. Add `imagePullSecrets` if it is private. |
| S3 endpoint, region, bucket | `env` of `dsview_backup_cronjob.yaml`, and `backup_s3_policy.json` (same bucket and prefix) |

The Ingresses set no `secretName`: the cluster must provide a default TLS certificate for
`*.$ZONE`, and its DNS must point to the ingress controller.

---

## 1. Prerequisites

- `kubectl`, with access to the cluster.
- `htpasswd` (`sudo apt-get install apache2-utils`).
- For backups and restores from your machine: the `aws` CLI and the PostgreSQL client tools
  (`sudo apt-get install postgresql-client`).

## 2. Create the secrets

### 2.1 `dsview-secret`

Copy `.env.example` to `.env` and fill in these values:

| Key | Used by |
|-----|---------|
| `POSTGRES_PASSWORD` | PostgreSQL, backup, admin tasks |
| `POSTGRES_READWRITE_PASSWORD` | api, dashboard, labels |
| `POSTGRES_READONLY_PASSWORD` | mcp, digest |
| `MISTRAL_API_KEY` | all services |
| `VAULT_REPOSITORY`, `GITHUB_USERNAME`, `GITHUB_USER_EMAIL`, `GITHUB_TOKEN` | api |
| `LOGFIRE_TOKEN` | api, mcp, digest |
| `DIGEST_SMTP_USER`, `DIGEST_SMTP_PASSWORD`, `DIGEST_EMAIL_TO` | digest |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | backup |

The AWS keys must not expire, so don't use the session credentials of an Onyxia service.
Create an access key in the MinIO console, restricted with the policy in
`kubernetes/backup_s3_policy.json`. It can write and delete backups, but not read them.

Create the secret, or update it after a change in `.env`:

```bash
kubectl create secret generic dsview-secret -n "$NS" --from-env-file=.env \
  --dry-run=client -o yaml | kubectl apply -f -
```

### 2.2 Basic auth

The dashboard and labelling UI share the same secret. `htpasswd` prompts for the password. Use a
long random one for `mcp`, for example from `openssl rand -hex 24`: clients store it, nobody types it.
An Ingress whose secret is missing doesn't serve any request.

```bash
for name in ingest dashboard mcp; do
  htpasswd -n <username> | kubectl create secret generic "basic-auth-dsview-$name" \
    -n "$NS" --from-file=auth=/dev/stdin
done
```

## 3. Deploy

### 3.1 Apply the manifests

```bash
kubectl apply -n "$NS" -f kubernetes/dsview_deployment.yaml \
  -f kubernetes/dsview_digest_cronjob.yaml -f kubernetes/dsview_backup_cronjob.yaml
kubectl get pods -n "$NS" -w
```

The pods become `Ready` before the database is initialised. Don't ingest anything until
the next two steps are done.

### 3.2 Create the tables

Run this on a fresh database, and after any release that adds tables. It is idempotent, and
runs as `postgres` because `dsview` can't create tables:

```bash
PG_ADMIN_PASSWORD=$(kubectl get secret dsview-secret -n "$NS" \
  -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)

kubectl exec -n "$NS" deploy/dsview-api -- \
  env POSTGRES_USER=postgres POSTGRES_PASSWORD="$PG_ADMIN_PASSWORD" \
  uv run python -m dsview.db.init_db
```

### 3.3 Create the database users

This needs the schemas of the previous step. The passwords are read from `dsview-secret`:

```bash
create_user() {  # <sql script> <password setting> <secret key>
  local password
  password=$(kubectl get secret dsview-secret -n "$NS" -o jsonpath="{.data.$3}" | base64 -d)
  kubectl exec -i -n "$NS" dsview-postgres-0 -- \
    psql -U postgres -d defaultdb -v ON_ERROR_STOP=1 \
    -c "SET app.$2 = '$password'" -f - < "kubernetes/$1"
}

create_user create_dsview_user.sql rw_user_password POSTGRES_READWRITE_PASSWORD
create_user create_readonly_user.sql readonly_user_password POSTGRES_READONLY_PASSWORD
```

Re-running it restores missing grants but doesn't change the password of an existing user.
For that:

```bash
kubectl exec -it -n "$NS" dsview-postgres-0 -- \
  psql -U postgres -d defaultdb -c '\password dsview'
```

### 3.4 Verify

```bash
# Expect {"status":"healthy","database":"connected"}
curl -u <username> "https://dsview-ingest.$ZONE/health"

# Ingest a content, then follow it in the logs
curl -u <username> -X POST "https://dsview-ingest.$ZONE/ingest" \
  -H "Content-Type: application/json" -d '{"link":"https://example.com/some-article"}'
kubectl logs -n "$NS" deploy/dsview-api -f

# Expect 401: the MCP server refuses anonymous requests
curl -s -o /dev/null -w '%{http_code}\n' "https://dsview-mcp.$ZONE/mcp"
```

Then open the dashboard and the labelling UI, and connect an MCP client.

### 3.5 Connect an MCP client

Clients send the basic auth credentials in a fixed `Authorization` header. Build its value with:

```bash
echo "Basic $(printf '%s' '<username>:<password>' | base64 -w0)"
```

- **Claude Code**:
  ```bash
  claude mcp add --scope user --transport http dsview "https://dsview-mcp.$ZONE/mcp" \
    --header "Authorization: Basic <base64 value>"
  ```
- **claude.ai**: add a custom connector with the URL `https://dsview-mcp.lab.sspcloud.fr/mcp`, and
  an `authorization` request header set to the whole value, `Basic ` included. If the dialog asks
  for an API key instead, send it as **Authorization (no prefix)**. The authentication of an
  existing connector can't be edited: remove it and add it again, with the same name.

The server also serves two [skills](https://claude.com/docs/connectors/building/skills), `search`
and `explore` (in `dsview/mcp/skills/`). Claude Code lists them as `/dsview:search` and
`/dsview:explore`; it needs a recent version, and Team and Enterprise organizations may have to
turn MCP skills on. Disable any personal copy of the former `dsview-kb` skill once they load.

The Ingress allows 5 requests per second per client IP, with short bursts above it. Beyond that it
answers `503`.

Inside the cluster, use `http://dsview-mcp-service.<namespace>.svc.cluster.local:8000/mcp`. It
doesn't go through the Ingress, so it needs no credentials and has no rate limit: **basic auth
doesn't protect the server from other pods**.

The server only answers to `localhost` and to the hosts listed in `MCP_ALLOWED_HOSTS`, set on
the `dsview-mcp` Deployment: the public hostname and the in-cluster service name. Change it with
the Ingress host or the namespace. Any other `Host` header gets a `421`.

---

## 4. Release a new version

1. Bump `version` in `pyproject.toml`, commit, then tag:
   ```bash
   git tag vX.Y.Z
   git push && git push --tags
   ```
2. Wait for the `Docker` GitHub Actions workflow. It publishes each image as `:vX.Y.Z` and
   `:latest`.
3. If the manifests changed, apply them ([3.1](#31-apply-the-manifests)).
4. Restart the services to pull `:latest`. The digest pulls it on its next run.
   ```bash
   kubectl rollout restart deployment -n "$NS" \
     dsview-api dsview-dashboard dsview-labels dsview-mcp
   ```
5. If the release adds tables, create them ([3.2](#32-create-the-tables)).

## 5. Operations

### Run a CronJob now

For example, back up the database before a schema change. Use `dsview-digest` to send the
digest instead.

```bash
JOB=dsview-backup
kubectl create job -n "$NS" --from="cronjob/$JOB" "$JOB-manual"
kubectl logs -n "$NS" "job/$JOB-manual" --all-containers -f
kubectl delete job -n "$NS" "$JOB-manual"
```

### Backups

The backup CronJob dumps the database to `s3://tdurouchoux/dsview/backups/` and keeps the
last 7 days. Nothing is deleted when a dump or an upload fails. List the backups with your
own S3 credentials:

```bash
aws s3 ls s3://tdurouchoux/dsview/backups/
```

The Obsidian vault is not included: it can be regenerated from the database.

### Restore a backup

> **Destructive**: everything written since the backup is lost. If the database is still
> readable, back it up first.

Run these commands from the repository root.

1. Download the backup, with your own S3 credentials:
   ```bash
   aws s3 cp s3://tdurouchoux/dsview/backups/<file>.dump ./backup/
   ```
2. Stop the services:
   ```bash
   kubectl scale deployment -n "$NS" --replicas=0 \
     dsview-api dsview-dashboard dsview-labels dsview-mcp
   ```
3. Restore through a port-forward. If it fails, the database is left as it was.
   ```bash
   kubectl port-forward -n "$NS" svc/dsview-postgres 5432:5432 &
   POSTGRES_HOST=127.0.0.1 POSTGRES_USER=postgres POSTGRES_PASSWORD='<postgres password>' \
     uv run dsview restore-db --backup-file ./backup/<file>.dump
   ```
   On a new database, create the users now ([3.3](#33-create-the-database-users)). If they
   already exist, `restore-db` restores their grants.
4. Restart the services with the command of step 2 and `--replicas=1`, then
   [verify](#34-verify).
5. Run `uv run dsview regen-vault` with the same `POSTGRES_*` variables as in step 3, to realign
   the Obsidian vault with the database.

## 6. Teardown

> **Destructive**: `dsview_deployment.yaml` contains the database volume, so deleting it
> deletes **all the data**. To only stop the services, scale them to 0.

```bash
kubectl delete -n "$NS" -f kubernetes/dsview_deployment.yaml \
  -f kubernetes/dsview_digest_cronjob.yaml -f kubernetes/dsview_backup_cronjob.yaml
kubectl delete secret -n "$NS" \
  dsview-secret basic-auth-dsview-ingest basic-auth-dsview-dashboard basic-auth-dsview-mcp
```

## 7. Troubleshooting

| Symptom | Likely cause and fix |
|---------|----------------------|
| `CreateContainerConfigError` | A key is missing from `dsview-secret` ([2.1](#21-dsview-secret)). |
| `ImagePullBackOff` | The registry is private or unreachable: add `imagePullSecrets`. |
| `connection refused` to PostgreSQL | `dsview-postgres-0` is not ready, or `POSTGRES_HOST` is wrong. |
| `password authentication failed` for `dsview` or `dsview_ro` | The user doesn't exist, or its password differs from `dsview-secret` ([3.3](#33-create-the-database-users)). |
| `permission denied for schema` or `for table` | Grants are missing, typically after a restore: re-run [3.3](#33-create-the-database-users). |
| `permission denied for database` in `init_db` | It ran as `dsview` instead of `postgres` ([3.2](#32-create-the-tables)). |
| Ingestion fails, tables not found | The tables were not created ([3.2](#32-create-the-tables)). |
| 404, no address or TLS error on a URL | DNS, Ingress namespace or default certificate ([Target environment](#target-environment)). |
| `421` from the MCP server | The hostname isn't in `MCP_ALLOWED_HOSTS`. Apply the manifests ([3.1](#31-apply-the-manifests)). |
| `401` from the MCP server | The client sends no `Authorization` header, or a wrong one ([3.5](#35-connect-an-mcp-client)). |
| `503` from a URL with basic auth | Its `basic-auth-dsview-*` secret is missing ([2.2](#22-basic-auth)), or the pod is down. On the MCP server, it can also be the rate limit. |
| Digest not received | `DIGEST_*` keys are missing or wrong: check the logs of the last `dsview-digest` job. |
| Backup fails with `InvalidAccessKeyId` or `AccessDenied` | The `AWS_*` keys are wrong, expired or too restricted ([2.1](#21-dsview-secret)). |
