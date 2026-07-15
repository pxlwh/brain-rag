---
title: Backup pipeline
tags: [infrastructure, backup]
status: done
---

# Backup pipeline

The backup strategy follows 3-2-1: three copies, two media, one offsite.

- **Local snapshots** run hourly and daily via ZFS.
- **Offsite** is a nightly encrypted push to remote object storage.
- Freshness is monitored and alerts fire if a backup is stale past its window.

We chose ZFS over btrfs for the snapshot send/receive story and checksum integrity.
