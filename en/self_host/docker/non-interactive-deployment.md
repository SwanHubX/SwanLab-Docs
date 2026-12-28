# Non-Interactive Deployment

For CI, pipelines, and batch scripts. Run these commands from `self-hosted/docker-v2/`.

Install commands use `-s` to skip confirmation, and upgrade commands use `-y`. Do not rely on terminal type to skip prompts.

## Install

Prepare an environment file:

```bash
cp .env.example /secure/swanlab.env
chmod 600 /secure/swanlab.env
# Edit the file for this environment
```

Local service passwords can be left empty and are generated during installation. When using external PostgreSQL, Redis, ClickHouse, or object storage, fill in the connection settings, accounts, and bucket names first. The script does not connect to external services to verify credentials or bucket availability.

Install:

```bash
./install.sh /opt/swanlab -e /secure/swanlab.env -s
```

For offline installation, load images matching the current SwanLab version first, then add `-o`:

```bash
./install.sh /opt/swanlab -e /secure/swanlab.env -s -o
```

## Upgrade and Rollback

```bash
./upgrade.sh /opt/swanlab --check
./upgrade.sh /opt/swanlab -y

# Select an image version
./upgrade.sh /opt/swanlab --version <VERSION> -y

# Offline upgrade
./upgrade.sh /opt/swanlab -o -y

# Rollback
./upgrade.sh /opt/swanlab --rollback /opt/swanlab/backups/pre-upgrade-<TIMESTAMP>/ -y
```

Back up the databases before upgrading. Failed upgrades do not roll back automatically; follow the script output to repair the deployment or roll back. Rollback restores configuration and images only; it does not reverse database migrations or restore data. Before rolling back, confirm that the databases are compatible with the previous images and restore the database backup first if needed.

## Status Checks

```bash
./check.sh /opt/swanlab
./configure.sh /opt/swanlab --status
```

`configure.sh` requires an interactive terminal to change data services or scale metric buffering. For automated deployment, write external service settings to the environment file first.
