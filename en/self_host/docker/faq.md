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

With SwanLab's built-in object storage, upload requests use SwanLab's access port. Port `9000` does not need to be opened separately.

With external object storage, if you encounter an error such as:

```bash
swanlab: Upload error: An error occurred (InvalidAccessKeyId) when calling the PutObject operation: The Access Key Id you provided does not exist in our records.
```

Check the external storage settings in `./swanlab/.env`:

- Confirm the Access Key and Secret Key.
- Confirm the service endpoint and public access address.
- Confirm that the public and private buckets exist.
- Confirm that the server can reach the external storage address and port.
