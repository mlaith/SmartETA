# Kubernetes (K3s) manifests: DRAFT, NOT YET VERIFIED

These are Stage 2 drafts. They have not been applied to a cluster yet.
Plan: build the image locally (`docker build -t smarteta-api:0.1 .`), import it
into K3s (`docker save smarteta-api:0.1 | sudo k3s ctr images import -`), then
`kubectl apply -f k8s/`.
