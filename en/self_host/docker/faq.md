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
