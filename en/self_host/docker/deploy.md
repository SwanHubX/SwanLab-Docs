# Upgrade a Legacy Docker Deployment

Starting with 3.7.0, the `docker/` directory no longer includes installation or upgrade scripts. For a fresh install, see the [Docker Self-Hosted Deployment Guide](./deploy-v2.md).

## Upgrading

If you deployed SwanLab from `docker/`, back up your databases and object storage and schedule downtime before upgrading.

Open an interactive terminal at the root of the `self-hosted` repository. Replace `../docker/swanlab` with your runtime directory if you used a custom path.

```bash
git pull
cd docker-v2
./upgrade.sh ../docker/swanlab --check
./upgrade.sh ../docker/swanlab
```

Review the preflight results and runtime directory before confirming the migration. The script upgrades in place and preserves your data and data paths. See [Upgrade and Rollback](./deploy-v2.md#_3-upgrade-and-rollback).
