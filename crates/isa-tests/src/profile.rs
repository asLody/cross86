use std::collections::{BTreeMap, BTreeSet};

use backend_aarch64::{HostFeatures, TranslationOptions};

use crate::case::ProfilePredicate;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProfileView {
    scalars: BTreeMap<String, String>,
    known_flags: BTreeSet<String>,
    enabled_flags: BTreeSet<String>,
}

impl ProfileView {
    pub fn add_scalar(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into().to_ascii_lowercase();
        let value = value.into().to_ascii_lowercase();
        self.scalars.insert(key, value);
    }

    pub fn add_flag(&mut self, name: impl Into<String>, enabled: bool) {
        let name = name.into().to_ascii_lowercase();
        self.known_flags.insert(name.clone());
        if enabled {
            self.enabled_flags.insert(name);
        }
    }

    fn resolve_scalar<'a>(&'a self, key: &str) -> Result<Option<&'a str>, String> {
        if let Some(value) = self.scalars.get(key) {
            return Ok(Some(value.as_str()));
        }

        if key.contains('.') {
            return Ok(None);
        }

        let mut matched: Option<&str> = None;
        for (full_key, value) in &self.scalars {
            let leaf = full_key.rsplit('.').next().unwrap_or(full_key.as_str());
            if leaf == key {
                if matched.is_some() {
                    return Err(format!(
                        "profile key '{key}' is ambiguous; use full path in config"
                    ));
                }
                matched = Some(value.as_str());
            }
        }

        Ok(matched)
    }
}

pub fn from_translation_options(
    options: TranslationOptions,
    host_features: HostFeatures,
) -> ProfileView {
    let mut view = ProfileView::default();
    options.each_scalar(|key, value| {
        view.add_scalar(key, value);
    });
    host_features.each_flag(|flag, enabled| {
        view.add_flag(flag, enabled);
    });

    view
}

pub fn matches(predicates: &[ProfilePredicate], view: &ProfileView) -> Result<bool, String> {
    for predicate in predicates {
        let matched = match predicate {
            ProfilePredicate::Has(flag) => {
                if !view.known_flags.contains(flag) {
                    return Err(format!("unknown profile feature '{flag}'"));
                }
                view.enabled_flags.contains(flag)
            }
            ProfilePredicate::Eq { key, value } => {
                let Some(found) = view.resolve_scalar(key)? else {
                    return Err(format!("unknown profile key '{key}'"));
                };
                found == value
            }
            ProfilePredicate::Ne { key, value } => {
                let Some(found) = view.resolve_scalar(key)? else {
                    return Err(format!("unknown profile key '{key}'"));
                };
                found != value
            }
        };

        if !matched {
            return Ok(false);
        }
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use backend_aarch64::TsoMode;

    #[test]
    fn leaf_lookup_resolves_unique_key() {
        let view = from_translation_options(
            TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                ..TranslationOptions::default()
            },
            HostFeatures::RCPC2,
        );

        let predicates = [
            ProfilePredicate::Eq {
                key: "tso_mode".to_owned(),
                value: "acqrel".to_owned(),
            },
            ProfilePredicate::Has("rcpc2".to_owned()),
        ];
        let matched = match matches(&predicates, &view) {
            Ok(value) => value,
            Err(err) => panic!("profile match failed: {err}"),
        };
        assert!(matched);
    }

    #[test]
    fn unknown_profile_key_is_rejected() {
        let view = from_translation_options(
            TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                ..TranslationOptions::default()
            },
            HostFeatures::empty(),
        );
        let predicates = [ProfilePredicate::Eq {
            key: "does_not_exist".to_owned(),
            value: "x".to_owned(),
        }];

        let err = match matches(&predicates, &view) {
            Ok(_) => panic!("expected unknown key failure"),
            Err(err) => err,
        };
        assert!(err.contains("unknown profile key"));
    }
}
