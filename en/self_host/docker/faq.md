# FAQ

## How to change the port?

SwanLab uses port `8000` by default.

### Change it before installation

When running `./install.sh`, enter the desired port, such as `80`, at the access port prompt.

### Change it after installation

Open `./swanlab/.env`, change `EXPOSE_PORT=8000` to the desired port, for example `EXPOSE_PORT=80`, then apply the configuration from the runtime directory:

```bash
cd ./swanlab
docker compose up -d
```

If the deployment is public, allow the new port in the firewall or security group.

## What to Do When Uploading Media Files Results in an Error

SwanLab Docker deployments run a built-in MinIO object store, and upload requests are routed through SwanLab's access port by the gateway. Port `9000` does not need to be opened separately.

If media uploads fail, run `./check.sh` from `self-hosted/docker-v2/` to verify container health (especially MinIO and the gateway) and confirm that clients can reach SwanLab's access port.

## How do I upgrade or roll back a legacy Docker deployment? {#legacy-upgrade-rollback}

Run the commands below from `self-hosted/docker-v2/`. Replace `./swanlab` with the runtime directory of your legacy deployment.

Cross-architecture migration and rollback do not support Compose override files (such as `docker-compose.override.yaml`). Back them up and move them out of the run directory first, verify the base configuration, and reapply customizations for the target architecture after switching.

When running `./upgrade.sh` on a legacy deployment from before 3.7.0:

- Targets below 3.7.0 (for example `./upgrade.sh ./swanlab --version 3.6.4`) keep the legacy Fluent Bit architecture.
- Targets starting at 3.7.0 migrate the deployment to docker-v2 in place after you confirm, keeping the runtime directory, data path, and existing data while backing up the old configuration to `backups/pre-migrate-<TIMESTAMP>`.
- An existing docker-v2 deployment cannot run images below 3.7.0 via `--version`. To return to the legacy architecture, roll back using the original migration backup in the same runtime directory:

```bash
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-migrate-<TIMESTAMP>
```

Legacy rollback restores the old application and gateway configuration while PostgreSQL, Redis, ClickHouse, and MinIO keep their current versions and data. Pause uploads before rolling back; the script waits for buffered metrics to reach ClickHouse and aborts if it cannot confirm delivery. The access port may change, and older versions may fail to display charts, metrics, or entire sections created with newer features.

## What happens to external data services when I upgrade or roll back docker-v2? {#external-data-services}

If the current docker-v2 deployment uses external data services, upgrading or rolling back switches it to local services. The script keeps the external data intact and does not import it automatically. It saves the original connection settings in `backups/pre-upgrade-<timestamp>/.env` or `backups/pre-rollback-<timestamp>/.env`. Subsequent upgrades and rollbacks keep using local services, even when you select a backup from before the switch.
