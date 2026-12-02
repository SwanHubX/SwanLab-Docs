# Deploying with Kubernetes <img src="/kubernetes.svg" class="deploy-logo" alt="Kubernetes" /> <VersionBadge version="v3.6.4" />

> To migrate from Docker to Kubernetes, see [Migrating from Docker to Kubernetes](../docker/migration-docker-kubernetes.md).  
> Kubernetes deployments require SwanLab Python SDK `>= 0.7.6`.

Follow the steps below to deploy self-hosted SwanLab on [Kubernetes](https://kubernetes.io/).

![swanlab kubernetes logo](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/kubernetes/logo.png)

<br>

**Resources & Terminology:**

- [SwanHubX/charts Releases](https://github.com/SwanHubX/charts/releases): Official SwanLab Kubernetes Helm chart repository
- `swanlab-self-hosted`: Default **Helm release name** for your self-hosted SwanLab deployment
- `<your_namespace>`: Kubernetes namespace where SwanLab is deployed (replace with your actual namespace)

## 🧱 Prerequisites

Before deploying self-hosted SwanLab on Kubernetes, ensure your cluster and supporting infrastructure meet the following requirements:

| Software / Infrastructure | Version / Requirement | Notes                                                                                                                                                                                                                                    |
| ------------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kubernetes                | v1.24 or later        | Officially tested and validated on v1.24+. Earlier versions are not recommended due to potential API compatibility and stability issues.                                                                                                 |
| Helm                      | >= 3.9                | The SwanLab chart relies on features introduced in Helm v3.9+ and is incompatible with older versions or Helm v2 (Tiller).                                                                                                               |
| RBAC Permissions          | Namespace Admin       | The deploying account must have **write permissions** in the target SwanLab namespace, covering core resources such as `Deployment`, `StatefulSet`, `Service`, `PVC`, `Secret`, and `ConfigMap`.                                         |
| Outbound Network (Egress) | \*.swanlab.cn         | Cluster nodes need internet access (or a NAT gateway), with **≥ 100 Mbps** egress bandwidth recommended:<br>1. `repo.swanlab.cn`: Pull application container images.<br>2. `api.swanlab.cn`: Online license activation and verification. |
| Object Storage            | AWS S3-compatible     | Experiment media and uploaded files are stored in object storage by default. For lower storage costs, we recommend integrating an **external AWS S3-compatible object storage service**.                                                 |

## 🧾 Resource Inventory

### Cloud Infrastructure

| Resource                    | Quantity | Specs & Requirements                                                                          | Notes                                                                   |
| --------------------------- | -------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Cloud Server (Compute Node) | ≥ 3      | At least 4 vCPU, 8 GB RAM                                                                     | Size according to actual team usage                                     |
| Object Storage Bucket       | 1        | AWS S3 API-compatible                                                                         | Public and private storage can share one bucket or use separate buckets |
| Cloud Disk / Block Storage  | 5        | NVMe SSD recommended for I/O performance; must support **snapshots** and **online expansion** | Persistent storage for core databases and the Vector buffer queue       |

> Disk count assumes external object storage. If you enable the built-in MinIO (not recommended), provision 1 additional volume.

### Application Service Images

::: tip
Application image tags in `values.yaml` are set to **empty strings by default** so the Helm templates automatically inject the matching release version. You generally don't need to change them unless applying a specific hotfix image.

:::

| Component      | Image                                                      | `values.yaml` Path     | Description                                 |
| -------------- | ---------------------------------------------------------- | ---------------------- | ------------------------------------------- |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:<APP_VERSION>` | `service.server.image` | Core backend API service                    |
| swanlab-auth   | `repo.swanlab.cn/self-hosted/swanlab-auth:<APP_VERSION>`   | `service.auth.image`   | Authentication and authorization service    |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:<APP_VERSION>`  | `service.house.image`  | Backend OLAP service for experiment metrics |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:<APP_VERSION>`  | `service.cloud.image`  | Frontend experiment chart rendering service |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:<APP_VERSION>`   | `service.next.image`   | Frontend web UI                             |

### Infrastructure Images

::: warning ⚠️ Note

- If you [connect an external service](./configuration.md#external-base-service-integration-integrations) for any storage component, you can ignore its corresponding image below.
- Because cluster permission models vary widely, the Kubernetes chart does not use database Operators yet—**built-in databases run as single instances**.
- To connect self-managed or cloud-hosted high-availability databases, see [Custom Value Configuration](./configuration.md).
- Before connecting an external database, we recommend measuring the network RTT between your cluster and the database instance (see [FAQ](./faq.md#slow-response-how-to-test-the-rtt-between-the-cluster-and-external-databases)).

:::

| Component  | Image                                                                  | `values.yaml` Path              | Description                                                       |
| ---------- | ---------------------------------------------------------------------- | ------------------------------- | ----------------------------------------------------------------- |
| Traefik    | `repo.swanlab.cn/public/traefik:3.6`                                   | `gateway.image`                 | Reverse proxy / API gateway                                       |
| Identify   | `repo.swanlab.cn/public/swanlab-helper/identify:v2.1`                  | `gateway.identifyImage`         | Gateway authentication helper                                     |
| Busybox    | `repo.swanlab.cn/public/busybox:1.37.0`                                | `helper.image`                  | Init container helper                                             |
| Vector     | `repo.swanlab.cn/public/vector:0.51.1-debian`                          | `vector.image`                  | Metric aggregation and forwarding                                 |
| PostgreSQL | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | `dependencies.postgres.image`   | Relational database (users, projects, and experiment metadata)    |
| Redis      | `repo.swanlab.cn/self-hosted/redis-stack:7.4.0-v8`                     | `dependencies.redis.image`      | Cache and session store                                           |
| ClickHouse | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | `dependencies.clickhouse.image` | Columnar database for experiment metrics and logs                 |
| MinIO      | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-09-07T16-13-09Z` | `dependencies.s3.image`         | S3-compatible object storage (experiment media and exported logs) |
| MinIO MC   | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-08-13T08-35-41Z`    | `dependencies.s3.mcImage`       | MinIO CLI client (bucket initialization, etc.)                    |

::: warning
**⚠️ Note**: Starting with APP **`3.6.4`**, the `identify` image requires version `v2.1`. Make sure to update this image tag in `values.yaml` before upgrading.

:::

## 🪜 Installation Guide

::: info
This guide uses **external S3 object storage** together with **in-cluster databases backed by PVC-mounted cloud disks**.
:::

### 1. Create Secret

We recommend using an existing managed object storage service (must be AWS S3-compatible). Make sure you have created an **Access Key / Secret Key pair with write permissions**, then define a Secret using the template below:
::: details swanlab-self-hosted-secret.yaml template

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: swanlab-self-hosted-secret-s3
  namespace: <your_namespace> # Replace with your target namespace
type: Opaque
stringData:
  accessKey: xxxx
  secretKey: xxxx
```

:::

```bash
# Create the Secret in your cluster
kubectl apply -f swanlab-self-hosted-secret.yaml

# Verify the Secret
kubectl get secret swanlab-self-hosted-secret-s3 -n <your_namespace>
```

### 2. Create PVCs

Self-hosted SwanLab requires persistent storage for the following core services:

| Service              | PVC Name                                                                  | Recommended Size                                                               |
| -------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Redis                | `swanlab-redis-pvc`                                                       | ≥ 50Gi                                                                         |
| PostgreSQL           | `swanlab-postgres-pvc`                                                    | ≥ 100Gi                                                                        |
| ClickHouse           | `swanlab-clickhouse-pvc`                                                  | ≥ 1000Gi                                                                       |
| Vector               | `data-swanlab-self-hosted-vector-0` / `data-swanlab-self-hosted-vector-1` | ≥ 60Gi per replica (2 independent volumes)                                     |
| MinIO (**Optional**) | `swanlab-minio-pvc`                                                       | ≥ 1000Gi (not recommended; prefer an existing external object storage service) |

::: warning

- Set `storageClassName` to **the cloud disk StorageClass available in your cluster** (e.g., `cbs` on Tencent Cloud). It should support **dynamic volume expansion and snapshots**.
- Vector runs as a `StatefulSet`, so its PVC names **cannot be changed** by default.
- Make sure all `vector`, `postgres`, `redis`, and `clickhouse` PVCs reach the **Bound** state before continuing (if your `StorageClass` uses `WaitForFirstConsumer`, they will bind automatically when pods start).

:::

::: details swanlab-self-hosted-pvc.yaml template

```yaml
# ----------------------------
# PersistentVolumeClaim for Redis
# ----------------------------
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: swanlab-redis-pvc
  namespace: <your_namespace> # Replace with your target namespace
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 50Gi
  storageClassName: "" # Replace with your cluster's StorageClass
  volumeMode: Filesystem
---
# ----------------------------
# PersistentVolumeClaim for PostgreSQL
# ----------------------------
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: swanlab-postgres-pvc
  namespace: <your_namespace> # Replace with your target namespace
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 100Gi
  storageClassName: "" # Replace with your cluster's StorageClass
  volumeMode: Filesystem
---
# ----------------------------
# PersistentVolumeClaim for ClickHouse
# ----------------------------
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: swanlab-clickhouse-pvc
  namespace: <your_namespace> # Replace with your target namespace
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 1000Gi
  storageClassName: "" # Replace with your cluster's StorageClass
  volumeMode: Filesystem
---
# ----------------------------
# PersistentVolumeClaim for Vector-0
# ----------------------------
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: data-swanlab-self-hosted-vector-0
  namespace: <your_namespace> # Replace with your target namespace
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 60Gi
  storageClassName: "" # Replace with your cluster's StorageClass
  volumeMode: Filesystem
---
# ----------------------------
# PersistentVolumeClaim for Vector-1
# ----------------------------
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: data-swanlab-self-hosted-vector-1
  namespace: <your_namespace> # Replace with your target namespace
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 60Gi
  storageClassName: "" # Replace with your cluster's StorageClass
  volumeMode: Filesystem
```

:::

```bash
# Create PVCs
kubectl apply -f swanlab-self-hosted-pvc.yaml

# Check PVC status
kubectl get pvc -n <your_namespace>
```

### 3. Fill in Values

For a complete reference of `values.yaml` options, see [Custom Value Configuration](./configuration.md).

You can inspect the default [values.yaml template](https://github.com/SwanHubX/charts/blob/main/charts/self-hosted/values.yaml) for `swanlab-self-hosted` on GitHub, or print it with:

```bash
helm show values swanlab/self-hosted
```

We **strongly recommend keeping a copy of the `values.yaml` file used for deployment** to make future upgrades seamless. Below are the key sections to update:

#### 3.1 PVC Binding

Set `existingClaim` under `dependencies` for each component to match the PVC names created in Step 2:

| Component  | `values.yaml` Path                                  | PVC Name                 |
| ---------- | --------------------------------------------------- | ------------------------ |
| PostgreSQL | `dependencies.postgres.persistence.existingClaim`   | `swanlab-postgres-pvc`   |
| Redis      | `dependencies.redis.persistence.existingClaim`      | `swanlab-redis-pvc`      |
| ClickHouse | `dependencies.clickhouse.persistence.existingClaim` | `swanlab-clickhouse-pvc` |

Example configuration:

::: details Example dependencies PVC configuration

::: code-group

```yaml [PostgreSQL]
dependencies:
  postgres: # PostgreSQL configuration
    fullnameOverride: ""

    image: # Image configuration
      # Full image repository path (e.g., ghcr.io/cloudnative-pg/postgresql)
      repository: repo.swanlab.cn/self-hosted/postgres
      # Image tag/version (16.x or later recommended)
      tag: "16.1"
      # Kubernetes image pull policy (Always, IfNotPresent, Never)
      pullPolicy: "IfNotPresent"

    username: ""
    password: ""

    persistence: # Persistent storage configuration
      # Kubernetes StorageClass for dynamic provisioning
      storageClass: "disk-cloud-auto"
      # Database volume size
      storageSize: "10Gi"

      # Use an existing PVC (leave empty to auto-provision a new PVC)
      existingClaim: "swanlab-postgres-pvc" # ⚠️ Usually only this field needs to be changed to match your PostgreSQL PVC name

    customLabels: {}
    customAnnotations: {}
    customPodLabels: {}
    customPodAnnotations: {}
    customTolerations: []
    customNodeSelector: {}
    resources: {}
```

```yaml [Redis]
dependencies:
  redis: # Redis configuration
    fullnameOverride: ""

    image: # Image configuration
      # Full image repository path (e.g., redis/redis-stack)
      repository: repo.swanlab.cn/self-hosted/redis-stack
      # Image tag/version
      tag: "7.4.0-v8"
      # Kubernetes image pull policy (Always, IfNotPresent, Never)
      pullPolicy: "IfNotPresent"

    persistence: # Persistent storage configuration
      storageClass: "disk-cloud-auto"
      storageSize: "10Gi"

      # Use an existing PVC (leave empty to auto-provision a new PVC)
      existingClaim: "swanlab-redis-pvc" # ⚠️ Usually only this field needs to be changed to match your Redis PVC name

    customLabels: {}
    customAnnotations: {}
    customPodLabels: {}
    customPodAnnotations: {}
    customTolerations: []
    customNodeSelector: {}
    resources: {}
```

```yaml [ClickHouse]
dependencies:
  clickhouse: # ClickHouse configuration
    fullnameOverride: ""

    image: # Image configuration
      # Full image repository path (e.g., clickhouse/clickhouse-server)
      repository: repo.swanlab.cn/self-hosted/clickhouse-server
      # Image tag/version
      tag: "24.3"
      pullPolicy: "IfNotPresent"

    # Authentication credentials
    # Leave empty if using existingSecret
    username: ""
    password: ""

    persistence: # Persistent storage configuration
      storageClass: "disk-cloud-auto"
      storageSize: "20Gi"

      # Use an existing PVC (leave empty to auto-provision a new PVC)
      existingClaim: "swanlab-clickhouse-pvc" # ⚠️ Usually only this field needs to be changed to match your ClickHouse PVC name

    customLabels: {}
    customAnnotations: {}
    customPodLabels: {}
    customPodAnnotations: {}
    customTolerations: []
    customNodeSelector: {}
    resources: {}
```

:::

#### 3.2 Application Image Tags

Leave `tag` as an **empty string** for all five application images under `service` (`server`, `auth`, `house`, `cloud`, `next`). The chart automatically injects the correct release tag when rendering.

#### 3.3 Vector Storage

Match `vector.persistence.storageClass` and `vector.persistence.storageSize` to the Vector PVCs you created. Update the default size to `60Gi`:

```yaml
vector:
  persistence:
    storageClass: "" # Replace with your cluster's StorageClass
    storageSize: "60Gi"
```

#### 3.4 External S3 Integration

Configure `integrations.s3` according to your object storage provider. Separating public and private buckets is recommended. If your cloud provider exposes a dedicated S3-compatible endpoint, be sure to use that endpoint. For full field details and examples, see [External S3 Integration](./configuration.md#recommended-external-object-storage-s3-integrations-s3). Below is an example using Alibaba Cloud OSS:

```yaml
integrations:
  s3:
    enabled: true
    existingSecret: "swanlab-self-hosted-secret-s3"
    public:
      ssl: true
      endpoint: "oss-cn-beijing.aliyuncs.com" # Replace with your actual S3 endpoint (without the bucket prefix)
      region: "cn-beijing"
      pathStyle: false
      port: 443
      domain: "https://<public_bucket>.oss-cn-beijing.aliyuncs.com" # Must include the https:// prefix
      bucket: "swanlab-public-bucket"
    private:
      ssl: true
      endpoint: "oss-cn-beijing.aliyuncs.com"
      region: "cn-beijing"
      pathStyle: false
      port: 443
      bucket: "swanlab-private-bucket"
```

::: warning CORS Configuration
⚠️ Note: Be sure to configure **CORS rules (allowing `GET`, `POST`, `PUT`, and `HEAD`)** in your object storage console and enable **public read access** on the public bucket. Otherwise, experiment image uploads may fail and user avatars may not render properly. See [FAQ: Object Storage Troubleshooting](./faq.md#object-storage-experiment-image-upload-failed-csv-and-logs-cannot-be-downloaded-avatar-display-abnormal).

:::

### 4. Add the Helm Repository

You can install self-hosted SwanLab on Kubernetes using [Helm](https://helm.sh/).

First, add the SwanLab Helm repository:

```bash
helm repo add swanlab https://helm.swanlab.cn
# Update repositories
helm repo update
# List available chart versions
helm search repo swanlab/self-hosted --versions

```

### 5. Install SwanLab

Choose one of the following installation methods based on your cluster's network access:

#### Option 1: Install from the Helm Repository

If your **cluster nodes can reach the Helm repository directly** (i.e., have direct access to `github.com`), install with:

> ⚠️ Note: Chart packages at https://helm.swanlab.cn are indexed against [GitHub Releases](https://github.com/SwanHubX/charts/releases). **Verify network connectivity beforehand.**

```bash
# Run a dry run first to validate template rendering
helm install swanlab-self-hosted swanlab/self-hosted \
  -f <your_own_values.yaml> \
  --namespace <your_namespace> \
  --dry-run
```

- Once the dry run succeeds without errors, remove `--dry-run` and run the command again to install.

#### Option 2: Install from a Local Chart Package

If your **cluster nodes cannot reach the Helm repository directly** (i.e., cannot access `github.com`), pull the chart via OCI and install from the local archive:

> If you hit a `401` authentication error, clear any cached Helm registry credentials with `helm registry logout <registry-host>`.

```bash
# Pull the chart package locally
helm pull oci://swanlab-registry.cn-hangzhou.cr.aliyuncs.com/chart/self-hosted --version <latest_chart_version>
# Extract the archive (creates a single self-hosted/ directory)
tar -zxvf self-hosted-<latest_chart_version>.tgz
```

Then validate and install from the local chart directory:

```bash
# Run a dry run first to validate template rendering
helm install swanlab-self-hosted ./self-hosted/ \
  -f <your_own_values.yaml> \
  --namespace <your_namespace> \
  --dry-run
```

- Once the dry run succeeds without errors, remove `--dry-run` and run the command again to install.

Installing `swanlab/self-hosted` deploys SwanLab onto your Kubernetes cluster. You should see output similar to the following:

```bash
Release "swanlab-self-hosted" has been upgraded. Happy Helming!
NAME: swanlab-self-hosted
LAST DEPLOYED: Sat Dec 13 17:52:05 2025
NAMESPACE: self-hosted
STATUS: deployed
REVISION: 6
TEST SUITE: None
NOTES:
Thank you for installing self-hosted!

Get the application URL by running these commands:

1. Access via kube-proxy:
   Run the following command to forward your local port 8080 to the service:
     kubectl port-forward --namespace self-hosted svc/swanlab-self-hosted 8080:80

   Then, you can access the service via:
     http://127.0.0.1:8080

2. Expose Service Externally:
   SwanLab self-hosted is not exposed to the public internet.
   If you wish to expose this service, you need to configure a LoadBalancer manually or use an Ingress Controller.

   Please refer to the official documentation for configuration details:
   https://docs.swanlab.cn/en/self_host/kubernetes/deploy.html
```

As shown above, `swanlab-self-hosted` is not exposed externally by default. You can access it locally via `kubectl port-forward`.
To **enable external access (via IP or domain)**, see [Configuring Application Access Entrypoint](./configuration.md#configuring-application-access-entrypoint).

To access SwanLab locally, run:

```bash
kubectl port-forward --namespace self-hosted svc/swanlab-self-hosted 8080:80
```

Then open `http://127.0.0.1:8080` in your browser to view the SwanLab activation page:

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/create-account.png)

## 📖 License Activation

### Personal Edition

Next, activate your primary account. Activation requires a license—for personal use, you can request one for free on the [SwanLab official website](https://swanlab.cn) under **Settings** → **Account & License**.

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/apply-license.png)

Once you have your license, return to the activation page, enter your username, password, password confirmation, and license key, then click **Activate** to finish creating your account.

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/quick-start.png)

### Enterprise Edition

To evaluate Enterprise Edition features, contact [contact@swanlab.cn](mailto:contact@swanlab.cn) and we will send a trial license to your email.

## ⚙️ Verification

After installation, run the following Python script to verify scalar and media logging:

::: details Metric Logging Test

```python
import swanlab
import random
import numpy as np  # Import NumPy

swanlab.login(
    api_key="xxxxx",
    host="https://xxxxx"
)

# Create a SwanLab project
swanlab.init(
    # Set the project name
    project="my-first-project",
    experiment_name="my-first-experiment",
    # Set hyperparameters
    config={
        "learning_rate": 0.02,
        "architecture": "CNN",
        "dataset": "CIFAR-100",
        "epochs": 10
    }
)

# Simulate a training run
epochs = 10
offset = random.random() / 5
for epoch in range(2, epochs):
    acc = 1 - 2 ** -epoch - random.random() / epoch - offset
    loss = 2 ** -epoch + random.random() / epoch + offset
    swanlab.log({
        "step_time": acc,
        "speed": loss
    })

# Generate a random noise image (64x64 RGB)
random_noise = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
img = swanlab.Image(random_noise, caption="Random Noise")
swanlab.log({
    "image": img
})

# [Optional] Finish the run (required in notebook environments)
swanlab.finish()

```

:::

Expected result:

<img src="https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/images/20260603151219153.png"  style="width:60%"/>

Verify the following items:

- ⬜ Scalar metrics are logged and plotted properly
- ⬜ Images upload and render properly
- ⬜ Metric CSV exports download cleanly
- ⬜ User avatars display properly

## ❓ FAQ

### Value Configuration

You can view all configurable parameters for `swanlab-self-hosted` [here](https://github.com/SwanHubX/charts/blob/main/charts/self-hosted/values.yaml).

For detailed field descriptions and best practices, see [Custom Value Configuration](./configuration.md), which covers:

- **Global Settings**: Pod anti-affinity, login domain, etc.
- **Application Services**: Replica counts, resource limits, labels, and annotations
- **Gateway**: Access entrypoint, ports, etc.
- **Built-in Data Services**: Storage configuration for PostgreSQL, Redis, ClickHouse, and MinIO
- **External Integrations**: Connecting external PostgreSQL, Redis, ClickHouse, and S3 object storage

#### [Replicas] What are the recommended replica counts for each service?

Based on production operational experience, below are our recommended replica counts. Update the `replicas` field for each service in `values.yaml` as needed:

| Service        | Replicas | Notes                                                                  |
| -------------- | -------- | ---------------------------------------------------------------------- |
| clickhouse     | 1        | [Fixed] Columnar database for experiment metrics                       |
| postgres       | 1        | [Fixed] Relational database for metadata and relationships             |
| redis          | 1        | [Fixed] In-memory store for caching and sessions                       |
| vector         | 2        | [Fixed] Metric aggregation and forwarding                              |
| traefik        | 2        | [Adjustable] Main gateway for traffic routing                          |
| swanlab-server | ≥ 3      | [Adjustable] Core SwanLab API service; scale with load                 |
| swanlab-auth   | 2        | [Adjustable] Authentication and authorization service; scale with load |
| swanlab-house  | ≥ 3      | [Adjustable] Experiment metrics analytics service; scale with load     |
| swanlab-next   | 2        | [Adjustable] Frontend web application                                  |
| swanlab-cloud  | 1        | [Adjustable] Frontend chart rendering service                          |

#### [Resource Limits] What are the recommended CPU and memory limits for each service?

> Coming soon

### Upgrades & Rollback

To upgrade SwanLab or roll back after a failed upgrade, see [Upgrading & Rollback](./upgrade.md).

### Prometheus Observability

See [Observability Configuration](./monitor-logging.md) for setup instructions.
