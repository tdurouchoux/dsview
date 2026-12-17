# DSView Deployment Guide

Step-by-step guide to deploy DSView onto the Kubernetes cluster and keep it running.

DSView is **not** deployed by CI. GitHub Actions only **builds and publishes the
Docker images** (see [How the images are built](#how-the-images-are-built)); the
actual deployment onto the cluster is done **manually** with `kubectl`, following
this guide.

> The Kubernetes manifests ship pre-configured for one environment (the
> `lab.sspcloud.fr` cluster, namespace `user-tdurouchoux`, images on
> `ghcr.io/tdurouchoux`). The steps in this guide are otherwise
> **environment-agnostic** — [Environment-specific settings](#environment-specific-settings)
> lists exactly what to change to deploy to a different cloud or cluster.

---

## Environment-specific settings

A small set of values is tied to the target environment. Set the variables below
to your target and change the corresponding manifest fields — everything else in
this guide works unchanged.

| Setting                   | Default (shipped)        | Where it appears                                  | For another environment |
|---------------------------|--------------------------|---------------------------------------------------|-------------------------|
| Namespace (`$NS`)         | `user-tdurouchoux`       | `metadata.namespace` in the 4 Ingresses (`dsview_deployment.yaml`) | Use your own namespace; set `$NS` and use it in every `kubectl` command. The other resources don't pin a namespace and follow the current context, so keep it consistent. |
| Host zone (`$ZONE`)       | `lab.sspcloud.fr`        | `spec.rules[].host` and `spec.tls[].hosts` in each Ingress | Use your own DNS zone; the four hosts become `dsview-{ingest,dashboard,labels,mcp}.$ZONE`. They must resolve to your ingress controller and match your TLS certificate. |
| Image registry/org (`$REG`) | `ghcr.io/tdurouchoux`  | `image:` in the application Deployments and digest CronJob          | Images are built by GitHub CI to `ghcr.io/tdurouchoux`; keep this unless you mirror them to your own registry (e.g. a private cloud). If the registry is private, add an `imagePullSecret` to each workload. |
| Ingress class             | `nginx`                  | `spec.ingressClassName` in each Ingress           | Match your cluster's ingress controller. |
| Storage class             | *(default, commented out)* | `spec.storageClassName` in the PVC              | Set to your cloud's block-storage class. |
| Postgres base image       | `postgres:15-alpine`     | `image:` in the StatefulSet and the backup CronJob (same major version) | Use an available mirror if Docker Hub is not reachable. |
| S3 storage                | `minio.lab.sspcloud.fr`, bucket `tdurouchoux` | `env` of `dsview_backup_cronjob.yaml`; `backup_s3_policy.json` | Set your own endpoint, region and bucket; keep the bucket and prefix identical in both files. |
| TLS                       | cluster default          | Ingress `tls` / cert-manager                      | Provide certificates for `$ZONE` (see [Prerequisites](#1-prerequisites)). |

Optional per-environment tuning: the container `resources` (requests/limits), the
CronJobs' `timeZone`, and `LOGFIRE_ENVIRONMENT` (set to `production` in the
manifests).

```bash
# Set these to your target environment before following the steps
NS=user-tdurouchoux
REG=ghcr.io/tdurouchoux
ZONE=lab.sspcloud.fr
```

> Longer-term, templating the manifests (kustomize or a Helm chart) would remove
> the need to edit them by hand for each environment.

---

## Components

Five application images (built from one codebase, one `*.Dockerfile` each) plus a
PostgreSQL database. The full application image reference is `$REG/dsview-<role>`
(e.g. `ghcr.io/tdurouchoux/dsview-api`):

| Component   | Image role      | Kind        | Port  | Notes |
|-------------|-----------------|-------------|-------|-------|
| Ingest API  | `dsview-api`    | Deployment  | 8000  | FastAPI. `/health`, `/ingest`, `/ingest/status`, `/relevance`. Basic-auth protected. |
| MCP server  | `dsview-mcp`    | Deployment  | 8000  | Exposes the knowledge graph to LLM clients. Long request timeouts, no auth. |
| Dashboard   | `dsview-dashboard` | Deployment | 2718 | Marimo dashboards. Basic-auth protected. |
| Labelling   | `dsview-labels` | Deployment  | 8501  | Streamlit, feeds the evaluation datasets. Basic-auth protected. |
| Digest      | `dsview-digest` | CronJob     | —     | Sends the weekly digest email (Mon 13:30 UTC). |
| Backup      | `postgres:15-alpine` + `amazon/aws-cli` | CronJob | — | Daily `pg_dump` to S3 (02:30 UTC), keeps the last 7 days. |
| PostgreSQL  | `postgres:15-alpine` | StatefulSet | 5432 | Backed by a 10 Gi PVC. Database `defaultdb`. |

**Database users.** No application service connects as the superuser. The two
application users must exist before the services can do real work — see
[Initialise the database](#33-initialise-the-database).

| User        | Rights                                                        | Used by |
|-------------|---------------------------------------------------------------|---------|
| `postgres`  | Superuser                                                     | Admin tasks only: `init_db`, user creation, backup / restore |
| `dsview`    | Read-write on the three schemas, no DDL                       | api, dashboard, labels |
| `dsview_ro` | Read-only on the three schemas                                | mcp, digest |

**URLs** (from the Ingresses; `$ZONE` is your host zone, default
`lab.sspcloud.fr`):

- Ingest API — `https://dsview-ingest.$ZONE`
- Dashboard  — `https://dsview-dashboard.$ZONE`
- Labelling  — `https://dsview-labels.$ZONE`
- MCP        — `https://dsview-mcp.$ZONE`

---

## How the images are built

`.github/workflows/docker-publish.yml` runs on every `v*.*.*` tag. It builds all
five images (matrix over `api, mcp, dashboard, labels, digest`), pushes them to
`ghcr.io/tdurouchoux/dsview-<role>` tagged with **both** `:latest` and the
version (e.g. `:v2.7.0`), and cosign-signs them.

So the release flow is: **bump the version → tag → push → images appear on
`ghcr.io`**. The cluster deployments use `:latest` with
`imagePullPolicy: Always`, so a new tag is picked up on the next rollout
([Release a new version](#4-release-a-new-version)).

---

## 1. Prerequisites

On the machine you run the deployment from, you need:

- `kubectl` configured with access to the cluster.
- `htpasswd` (from `apache2-utils`) to build the basic-auth secrets.
  ```bash
  sudo apt-get update && sudo apt-get install apache2-utils
  ```
- Access to `$REG` from the cluster. The images are built by GitHub CI to
  `ghcr.io/tdurouchoux` and follow the visibility of that repo — if the packages
  are **private** (or you mirror them elsewhere), create an `imagePullSecret` and
  add `imagePullSecrets` to each Deployment.
- A TLS certificate covering `*.$ZONE`. The Ingresses declare `tls.hosts` but no
  `secretName`, so they rely on a cluster-wide default (cert-manager
  ClusterIssuer or a wildcard secret on the ingress controller). Make sure that
  is in place, or the Ingresses will not serve TLS.
- A `.env` file at the repo root (from `.env.example`).

Before starting, set `$NS`, `$REG` and `$ZONE` to your target environment as in
[Environment-specific settings](#environment-specific-settings) — the commands in
this guide use them throughout.

---

## 2. Prepare the secrets (one-time)

### 2.1 The base `dsview-secret`

Start from `.env.example`:

```bash
cp .env.example .env
# then fill in the real values
```

The keys the manifests read from `dsview-secret` are:

| Key                        | Used by                       |
|----------------------------|-------------------------------|
| `POSTGRES_PASSWORD`        | PostgreSQL itself, backup and admin tasks (`postgres`) |
| `POSTGRES_READWRITE_PASSWORD` | api, dashboard, labels (`dsview`) |
| `POSTGRES_READONLY_PASSWORD` | mcp, digest (`dsview_ro`) |
| `MISTRAL_API_KEY`          | all services                  |
| `VAULT_REPOSITORY`         | api                           |
| `GITHUB_USERNAME` / `GITHUB_USER_EMAIL` / `GITHUB_TOKEN` | api (vault git sync) |
| `LOGFIRE_TOKEN`            | api, mcp, digest              |
| `DIGEST_SMTP_USER` / `DIGEST_SMTP_PASSWORD` / `DIGEST_EMAIL_TO` | digest |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | backup — long-lived service account, **not** the temporary session credentials of an Onyxia service |

Create the secret from the whole file (extra non-secret keys are harmless):

```bash
kubectl create secret generic dsview-secret -n "$NS" --from-env-file=.env
```

> To update it later without recreating:
> `kubectl create secret generic dsview-secret -n "$NS" --from-env-file=.env --dry-run=client -o yaml | kubectl apply -f -`

### 2.2 The basic-auth secrets

Two nginx basic-auth secrets, each holding an `htpasswd` file under the key
`auth`. The dashboard **and** labelling Ingresses share `basic-auth-dsview-dashboard`.

```bash
# Ingest API
htpasswd -c /tmp/auth-ingest <username>          # prompts for the password
kubectl create secret generic basic-auth-dsview-ingest -n "$NS" --from-file=auth=/tmp/auth-ingest
rm /tmp/auth-ingest

# Dashboard + Labelling
htpasswd -c /tmp/auth-dashboard <username>
kubectl create secret generic basic-auth-dsview-dashboard -n "$NS" --from-file=auth=/tmp/auth-dashboard
rm /tmp/auth-dashboard
```

To call the Ingest API yourself, the header is
`Authorization: Basic $(echo -n '<username>:<password>' | base64)`.

### 2.3 The S3 access key for the backups

The backup CronJob needs a MinIO access key **without expiry**. Create it with the
policy in `kubernetes/backup_s3_policy.json`, which limits it to listing, writing
and deleting the dumps under `dsview/backups/`. It cannot read them back: use your
own credentials to download a dump.

In the MinIO console, create an access key, enable the option restricting it
beyond your user policy, and paste the file's content. Then set `AWS_ACCESS_KEY_ID` /
`AWS_SECRET_ACCESS_KEY` in `.env` and update `dsview-secret` (see
[2.1](#21-the-base-dsview-secret)).

---

## 3. Deploy (first time)

### 3.1 Apply the manifests

`dsview_deployment.yaml` contains everything except the CronJobs — the
ServiceAccount, ConfigMap, PVC, PostgreSQL StatefulSet + Service, the four
application Deployments + Services, and the four Ingresses.

```bash
kubectl apply -f kubernetes/dsview_deployment.yaml
kubectl apply -f kubernetes/dsview_digest_cronjob.yaml
kubectl apply -f kubernetes/dsview_backup_cronjob.yaml
```

### 3.2 Wait for the pods

```bash
kubectl get pods -n "$NS" -w
```

All five pods (`dsview-postgres-0`, `dsview-api-*`, `dsview-dashboard-*`,
`dsview-labels-*`, `dsview-mcp-*`) should reach `Running`/`Ready`.

> The application pods become **Ready** even before the database is initialised —
> their startup and health checks do not depend on the application tables. The
> next step makes the database usable; nothing should be ingested until it is done.

### 3.3 Initialise the database

This is one-time, on a fresh PVC. It has two parts: create the schemas and
tables, then create the database users. Keep this order — the user scripts grant
privileges on schemas that must already exist.

**a. Create the schemas and tables.** The application does **not** create its
tables automatically (the DB engine is built lazily and there is no startup
hook), so run the initialisation once. Exec into the API pod, which carries the
core DB dependencies, overriding its `dsview` user with the `postgres` admin
(`dsview` has no DDL rights):

```bash
PG_ADMIN_PASSWORD=$(kubectl get secret dsview-secret -n "$NS" \
  -o jsonpath='{.data.POSTGRES_PASSWORD}' | base64 -d)

kubectl exec -n "$NS" deploy/dsview-api -- \
  env POSTGRES_USER=postgres POSTGRES_PASSWORD="$PG_ADMIN_PASSWORD" \
  uv run python -m dsview.db.init_db
```

This creates the `content`, `extraction` and `labels` schemas and every table if
they do not exist. It is idempotent — safe to re-run, and the command to re-run
after any release that adds tables.

<details>
<summary>Local equivalent (port-forward)</summary>

```bash
kubectl port-forward -n "$NS" svc/dsview-postgres 5432:5432 &
CONF_DIR=./config POSTGRES_HOST=127.0.0.1 POSTGRES_USER=postgres \
  POSTGRES_PASSWORD='<postgres password>' \
  uv run dsview init-db
```
</details>

**b. Create the database users.** Two roles are defined by the SQL scripts in
`kubernetes/`. Both scripts read the password from a Postgres GUC and are
idempotent: if the user already exists they keep it, password included, and only
re-apply the grants. Copy each script into the database pod and run it as
`postgres`, setting the GUC first.

*Read-write user `dsview`* — used by the api, dashboard and labels services. It
gets `SELECT, INSERT, UPDATE, DELETE` on every table of the three schemas, plus
their sequences. Default privileges extend this to tables `postgres` creates
later. It cannot create, alter or drop anything:

```bash
kubectl cp kubernetes/create_dsview_user.sql "$NS/dsview-postgres-0":/tmp/create_dsview_user.sql

kubectl exec -n "$NS" dsview-postgres-0 -- \
  psql -U postgres -d defaultdb -v ON_ERROR_STOP=1 \
  -c "SET app.rw_user_password = 'REPLACE_WITH_YOUR_READWRITE_PASSWORD'" \
  -f /tmp/create_dsview_user.sql
```

*Read-only user `dsview_ro`* — used by the mcp and digest services. It
gets `SELECT` on every table of the three schemas, with matching default
privileges, and `USAGE` on sequences:

```bash
kubectl cp kubernetes/create_readonly_user.sql "$NS/dsview-postgres-0":/tmp/create_readonly_user.sql

kubectl exec -n "$NS" dsview-postgres-0 -- \
  psql -U postgres -d defaultdb -v ON_ERROR_STOP=1 \
  -c "SET app.readonly_user_password = 'REPLACE_WITH_YOUR_READONLY_PASSWORD'" \
  -f /tmp/create_readonly_user.sql
```

The passwords must match `POSTGRES_READWRITE_PASSWORD` and
`POSTGRES_READONLY_PASSWORD` in `.env` / `dsview-secret` (see
[2.1](#21-the-base-dsview-secret)). To change the password of an existing user:

```bash
kubectl exec -it -n "$NS" dsview-postgres-0 -- \
  psql -U postgres -d defaultdb -c '\password dsview'
```

### 3.4 Verify

```bash
# API health (checks DB connectivity)
kubectl exec -n "$NS" deploy/dsview-api -- \
  uv run python -c "import urllib.request;print(urllib.request.urlopen('http://localhost:8000/health').read())"

# Ingresses have resolved addresses
kubectl get ingress -n "$NS"
```

Then, through the browser (or `curl` with the basic-auth header):

- `https://dsview-dashboard.$ZONE` — the Marimo dashboard.
- `https://dsview-labels.$ZONE` — the Streamlit labelling UI.
- `https://dsview-mcp.$ZONE` — the MCP endpoint (point an MCP client at it).
- `https://dsview-ingest.$ZONE/health` — should return
  `{"status":"healthy","database":"connected"}`.

Finally, smoke-test an ingestion end-to-end:

```bash
TOKEN=$(echo -n '<username>:<password>' | base64)
curl -s -X POST "https://dsview-ingest.$ZONE/ingest" \
  -H "Authorization: Basic $TOKEN" -H "Content-Type: application/json" \
  -d '{"link":"https://example.com/some-article"}'
```

Then watch the API logs (`kubectl logs -n "$NS" deploy/dsview-api -f`) and check
`/ingest/status` to confirm the content was processed.

---

## 4. Release a new version

1. Bump `version` in `pyproject.toml`.
2. Commit, tag, and push the tag. This triggers the image build:
   ```bash
   git commit -am "Bump version to X.Y.Z"
   git tag vX.Y.Z
   git push && git push --tags
   ```
3. Wait for the GitHub Actions `Docker` workflow to finish (all five images
   pushed, `:latest` updated).
4. Roll the deployments so they pull the new `:latest`:
   ```bash
   kubectl rollout restart deployment -n "$NS" \
     dsview-api dsview-dashboard dsview-labels dsview-mcp
   kubectl rollout status deployment -n "$NS" dsview-api
   ```
   The digest CronJob needs no restart — its next scheduled run pulls the new
   `:latest` automatically.
5. If the release changed the database schema, re-run the idempotent
   initialisation **as `postgres`** — the command of
   [3.3a](#33-initialise-the-database). The application users get access to the
   new tables through their default privileges.

> Pin to a version tag instead of `:latest` for reproducible deploys: change the
> `image:` fields to `$REG/dsview-<role>:vX.Y.Z`.

---

## 5. Day-2 operations

### Daily S3 backup

The `dsview-backup` CronJob (`kubernetes/dsview_backup_cronjob.yaml`) runs every
day at 02:30 UTC:

1. it dumps the whole database with `pg_dump`;
2. it uploads the dump to `s3://tdurouchoux/dsview/backups/dsview_<UTC timestamp>.dump`;
3. it deletes the backups older than the last 7 calendar days (today included).

Nothing is deleted when the dump or the upload fails. The bucket, prefix and
retention are set in the manifest's `env`, the time in `spec.schedule`.

```bash
# Check the last runs
kubectl get cronjob dsview-backup -n "$NS"
kubectl get jobs -n "$NS" | grep dsview-backup

# Run a backup on demand, e.g. before a schema change
kubectl create job -n "$NS" --from=cronjob/dsview-backup dsview-backup-manual
kubectl logs -n "$NS" job/dsview-backup-manual --all-containers -f
kubectl delete job -n "$NS" dsview-backup-manual   # frees the name for the next time

# List the backups (with your own S3 credentials)
aws s3 ls s3://tdurouchoux/dsview/backups/
```

### Restore a backup

> **Destructive**: everything written since the backup is lost. Run a backup on
> demand first if the current database is still readable.

The restore runs inside the database pod, whose `pg_restore` matches the server
version.

1. Download the backup with your own S3 credentials (the CronJob's key cannot read
   the dumps) and copy it to the database pod:
   ```bash
   aws s3 cp s3://tdurouchoux/dsview/backups/<file>.dump ./backup/
   kubectl cp ./backup/<file>.dump "$NS/dsview-postgres-0":/tmp/restore.dump
   ```
2. Stop the services, so that nothing reads or writes during the restore:
   ```bash
   kubectl scale deployment -n "$NS" --replicas=0 \
     dsview-api dsview-dashboard dsview-labels dsview-mcp
   ```
3. Restore. `--single-transaction` makes it all-or-nothing: on error, the database
   is left as it was.
   ```bash
   kubectl exec -n "$NS" dsview-postgres-0 -- \
     pg_restore -U postgres -d defaultdb --clean --if-exists \
     --no-owner --no-privileges --single-transaction /tmp/restore.dump
   ```
4. Re-run both user scripts of [3.3b](#33-initialise-the-database). **Do not skip
   it**: dumps carry no privileges and the restore recreates the schemas, so `dsview`
   and `dsview_ro` lose all their grants, and every service fails with
   `permission denied for schema ...`. On a fresh database, this also creates the
   users.
5. Restart the services and clean up:
   ```bash
   kubectl scale deployment -n "$NS" --replicas=1 \
     dsview-api dsview-dashboard dsview-labels dsview-mcp
   kubectl exec -n "$NS" dsview-postgres-0 -- rm /tmp/restore.dump
   ```
6. Check the result as in [3.4](#34-verify). The Obsidian vault is not part of the
   backup: run `dsview regen-vault` to realign it with the restored database.

### Backup / restore from a workstation

`dsview backup` and `dsview restore-db` do the same against a local `./backup/`
directory, through a port-forward. They need the PostgreSQL client tools
(`sudo apt-get install postgresql-client`), which are not in the application images.

```bash
kubectl port-forward -n "$NS" svc/dsview-postgres 5432:5432 &
export CONF_DIR=./config POSTGRES_HOST=127.0.0.1 POSTGRES_USER=postgres \
  POSTGRES_PASSWORD='<postgres password>'

uv run dsview backup
# Destructive, prompts to confirm. Uses the most recent ./backup/*.dump by default
uv run dsview restore-db --backup-file ./backup/<file>.dump
```

`restore-db` replaces steps 3 and 4 above: it restores in a single transaction and
re-grants their access to the `dsview_ro` / `dsview` users that already exist. Run it
from the repo root, with the services stopped (steps 2 and 5). On a fresh database
the users do not exist yet: create them afterwards as in
[3.3b](#33-initialise-the-database).

### Move an existing deployment off the `postgres` user

For a cluster deployed when the API and Dashboard still connected as `postgres`
(and the labelling UI as `dsview_ro`, which cannot save labels).
Create the user **before** applying the manifest, so the new pods can connect:

1. Add `POSTGRES_READWRITE_PASSWORD` to `.env` and update `dsview-secret` with the
   `--dry-run=client` command of [2.1](#21-the-base-dsview-secret).
2. Create the `dsview` user with the first script of
   [3.3b](#33-initialise-the-database). If it already existed, the script keeps
   its old password: set it with `\password dsview`.
3. Apply the manifest, which rolls out the API, Dashboard and labelling UI:
   ```bash
   kubectl apply -f kubernetes/dsview_deployment.yaml
   kubectl rollout status deployment -n "$NS" dsview-api
   kubectl rollout status deployment -n "$NS" dsview-dashboard
   kubectl rollout status deployment -n "$NS" dsview-labels
   ```
4. Check that no application connection uses `postgres` any more:
   ```bash
   kubectl exec -n "$NS" dsview-postgres-0 -- psql -U postgres -d defaultdb -c \
     "SELECT usename, client_addr, count(*) FROM pg_stat_activity
      WHERE client_addr IS NOT NULL GROUP BY 1, 2"
   ```
   Expect only `dsview` and `dsview_ro`, unless an admin task is running. A
   service shows up once it has made its first query.

### Trigger the digest manually

```bash
# Render + send on demand by spawning a Job from the CronJob
kubectl create job -n "$NS" --from=cronjob/dsview-digest dsview-digest-manual
kubectl logs -n "$NS" job/dsview-digest-manual -f
```

---

## 6. Teardown

```bash
kubectl delete -f kubernetes/dsview_deployment.yaml
kubectl delete -f kubernetes/dsview_digest_cronjob.yaml
kubectl delete -f kubernetes/dsview_backup_cronjob.yaml

# Secrets
kubectl delete secret dsview-secret basic-auth-dsview-ingest basic-auth-dsview-dashboard -n "$NS"

# Wipe the database (DESTRUCTIVE - removes the PVC and all data)
kubectl delete pvc dsview-postgres-pvc -n "$NS"
```

Add `--ignore-not-found=true` to the `delete` commands to make them idempotent.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| Pod stuck in `CreateContainerConfigError` | A key is missing from `dsview-secret`. Compare against the table in [2.1](#21-the-base-dsview-secret) and recreate the secret. |
| `dsview-api` crashes with `connection refused` to postgres | Postgres not ready yet, or wrong `POSTGRES_HOST`. Check `kubectl get pods` for `dsview-postgres-0`. |
| `password authentication failed` for `dsview` (api, dashboard, labels) or `dsview_ro` (mcp, digest) | The user was not created, or its password differs from the one in `dsview-secret`. See [3.3b](#33-initialise-the-database). |
| `permission denied for schema` / `for table` | The grants are missing, typically after a restore. Re-run the user scripts of [3.3b](#33-initialise-the-database). |
| `init_db` fails with `permission denied for database` | It ran as `dsview`. Run it as `postgres`, see [3.3a](#33-initialise-the-database). |
| Ingestion 500s / tables not found | The schemas/tables were not created. Run [3.3a](#33-initialise-the-database). |
| Ingress returns 404 / no address | The `*.$ZONE` DNS does not point at the ingress controller, or the namespace set in the Ingresses differs from `$NS`. |
| TLS errors / no certificate | No default cert for the Ingress hosts. Set up cert-manager or a wildcard `tls.secretName` (see [Prerequisites](#1-prerequisites)). |
| `ImagePullBackOff` | Images in `$REG` are not pullable (private registry, no mirror) — add an `imagePullSecret`. |
| Digest email not sent | `DIGEST_SMTP_*` / `DIGEST_EMAIL_TO` missing or wrong in `dsview-secret`; check the CronJob's Job logs. |
| Backup job fails on upload (`InvalidAccessKeyId`, `AccessDenied`) | `AWS_*` keys in `dsview-secret` are wrong, expired or lack write/delete access to the bucket. |

---

## 8. Notes & known limitations

- **Ollama is not a cluster dependency.** The `SEMANTIC_SCORE` model
  (`config/model.yaml`) uses the Ollama provider, whose host is hard-coded to
  `http://localhost:11434` (`dsview/model_utils/providers/ollama.py`, marked
  `TODO Configure this`). It is only exercised by the local `dsview evaluate`
  path, never by the deployed services — so no Ollama is needed in the cluster.
  If you want to evaluate in-cluster or against a remote Ollama, make
  `OLLAMA_HOST` configurable first.
- **Some environment values are fixed in the manifests.** The Ingress namespace
  and hosts, the image references, the ingress class and the storage class are
  written for the shipped environment. [Environment-specific
  settings](#environment-specific-settings) lists each one and where to change it
  for another cloud/cluster. The non-Ingress resources carry no namespace and land
  in the current context namespace, so keep that consistent with `$NS`.
- **TLS is delegated to the cluster.** The Ingresses set `tls.hosts` without a
  `secretName`, so they depend on a cluster-wide default certificate.
