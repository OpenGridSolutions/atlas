// SPDX-License-Identifier: AGPL-3.0-only

//! Role, node name and peer list from the command line. An incomplete or
//! contradictory configuration stops the boot with a message that names
//! the flag to fix.

/// What this process is in the cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Role {
    /// One node on its own: serves, switches on request, sends its own
    /// notifications.
    Single,
    /// Serves and switches only when told to; sends no notifications —
    /// the master collects its events.
    Worker,
    /// Serves with its own engine AND routes to the peers, coordinates
    /// model switches and sends all notifications.
    Master,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Worker => "worker",
            Self::Master => "master",
        }
    }
}

/// Another node, as the master addresses it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    pub name: String,
    /// Base URL without a trailing slash, e.g. `http://192.168.4.56:11434`.
    pub url: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterConfig {
    pub role: Role,
    pub node_name: String,
    /// The other nodes; non-empty exactly for the master.
    pub peers: Vec<Peer>,
}

/// Names end up in ids, log lines and push titles.
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

/// Parse `name=url,name=url`.
pub fn parse_peers(spec: &str) -> Result<Vec<Peer>, String> {
    let mut peers = Vec::new();
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (name, url) = item
            .split_once('=')
            .ok_or_else(|| format!("--peers: '{item}' is not of the form name=url"))?;
        let (name, url) = (name.trim(), url.trim().trim_end_matches('/'));
        if !valid_name(name) {
            return Err(format!(
                "--peers: node name '{name}' must be 1-32 characters of [A-Za-z0-9-]"
            ));
        }
        if !(url.starts_with("http://") || url.starts_with("https://")) || url.contains(' ') {
            return Err(format!(
                "--peers: '{url}' of node '{name}' is not an http(s) URL"
            ));
        }
        if peers.iter().any(|p: &Peer| p.name == name) {
            return Err(format!("--peers: node name '{name}' appears twice"));
        }
        peers.push(Peer {
            name: name.to_string(),
            url: url.to_string(),
        });
    }
    Ok(peers)
}

impl ClusterConfig {
    /// Check the three flags against each other.
    pub fn from_flags(
        role: Role,
        node_name: Option<&str>,
        peers: Option<&str>,
    ) -> Result<Self, String> {
        let node_name = node_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "--node-name is required: it names this node in ids, logs and notifications \
                 (the container hostname is a container id and does not identify the machine)"
                    .to_string()
            })?;
        if !valid_name(node_name) {
            return Err(format!(
                "--node-name '{node_name}' must be 1-32 characters of [A-Za-z0-9-]"
            ));
        }
        let peers = parse_peers(peers.unwrap_or(""))?;
        match role {
            Role::Master if peers.is_empty() => {
                return Err(
                    "--role master needs --peers name=url[,name=url…] with the other nodes"
                        .to_string(),
                );
            }
            Role::Single | Role::Worker if !peers.is_empty() => {
                return Err(format!(
                    "--peers is only valid with --role master (role is '{}')",
                    role.as_str()
                ));
            }
            _ => {}
        }
        if peers.iter().any(|p| p.name == node_name) {
            return Err(format!(
                "--peers must not list this node itself ('{node_name}')"
            ));
        }
        Ok(Self {
            role,
            node_name: node_name.to_string(),
            peers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peers_parse_as_name_url_pairs() {
        let p = parse_peers("dgx002=http://192.168.4.56:11434/, dgx003=http://10.0.0.23:11434")
            .unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].name, "dgx002");
        assert_eq!(p[0].url, "http://192.168.4.56:11434");
        assert_eq!(p[1].name, "dgx003");
        assert!(parse_peers("").unwrap().is_empty());
    }

    #[test]
    fn malformed_peers_name_the_problem() {
        assert!(parse_peers("dgx002").unwrap_err().contains("name=url"));
        assert!(
            parse_peers("dgx002=192.168.4.56:11434")
                .unwrap_err()
                .contains("http")
        );
        assert!(
            parse_peers("a=http://x,a=http://y")
                .unwrap_err()
                .contains("twice")
        );
        assert!(parse_peers("bad name=http://x").is_err());
    }

    #[test]
    fn every_role_needs_a_node_name() {
        for role in [Role::Single, Role::Worker, Role::Master] {
            let e = ClusterConfig::from_flags(role, None, Some("b=http://x")).unwrap_err();
            assert!(e.contains("--node-name"), "{e}");
        }
        assert!(ClusterConfig::from_flags(Role::Single, Some("dgx 1"), None).is_err());
    }

    #[test]
    fn master_needs_peers_and_the_others_must_not_have_any() {
        let e = ClusterConfig::from_flags(Role::Master, Some("dgx1"), None).unwrap_err();
        assert!(e.contains("--peers"), "{e}");
        let e = ClusterConfig::from_flags(Role::Worker, Some("dgx002"), Some("a=http://x"))
            .unwrap_err();
        assert!(e.contains("only valid with --role master"), "{e}");
        let ok =
            ClusterConfig::from_flags(Role::Master, Some("dgx1"), Some("dgx002=http://x")).unwrap();
        assert_eq!(ok.peers.len(), 1);
        assert!(ClusterConfig::from_flags(Role::Worker, Some("dgx002"), None).is_ok());
        assert!(ClusterConfig::from_flags(Role::Single, Some("dgx1"), None).is_ok());
    }

    #[test]
    fn the_master_is_not_its_own_peer() {
        let e = ClusterConfig::from_flags(Role::Master, Some("dgx1"), Some("dgx1=http://x"))
            .unwrap_err();
        assert!(e.contains("itself"), "{e}");
    }
}
