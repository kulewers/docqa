# Builds our three images: `docker buildx bake -f docker-bake.hcl`. The pipeline uses it to share one
# cache between jobs and to publish. The names without a registry are those in the Compose files.

variable "REGISTRY" {
  default = ""
}

variable "VERSION" {
  default = "latest"
}

function "tags" {
  params = [name]
  result = distinct(["${REGISTRY}docqa-${name}:${VERSION}", "${REGISTRY}docqa-${name}:latest"])
}

group "default" {
  targets = ["backend", "frontend", "database"]
}

target "base" {
  labels = {
    "org.opencontainers.image.source" = "https://github.com/kulewers/docqa"
  }
}

target "backend" {
  inherits = ["base"]
  context  = "backend"
  tags     = tags("backend")
}

target "frontend" {
  inherits = ["base"]
  context  = "frontend"
  tags     = tags("frontend")
}

target "database" {
  inherits = ["base"]
  context  = "database"
  tags     = tags("database")
}
