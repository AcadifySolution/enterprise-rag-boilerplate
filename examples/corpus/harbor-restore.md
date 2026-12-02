# Harbor restore runbook
Harbor backups run at midnight UTC. To restore Harbor, stop the worker, restore the snapshot, then restart the worker. Harbor retains snapshots for fourteen days.
