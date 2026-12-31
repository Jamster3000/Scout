//! This module provides functionality to identify and group duplicate images based on their embeddings.
//!
//! It includes functions to find groups of duplicates, and determine which image paths should be removed.
//! Loading the embeddings from the database lives in `database::duplicate`.

use crate::config::DUPLICATE_THRESHOLD;
use crate::search::vector::cosine_similarity;
use std::collections::HashSet;

pub type Embedded = (String, Vec<f32>);

/// Groups images whose embeddings are at or above the duplicate threshold.
/// The first image in each group (by path order) is the leader. Only groups with more than one member are returned.
///
/// # Arguments
/// * `images` - A slice of tuples containing image paths and their embeddings.
///
/// # Returns
/// * `Vec<Vec<String>>` - A vector of vectors, where each inner vector contains the paths of images that are duplicates of each other.
pub fn find_groups(images: &[Embedded]) -> Vec<Vec<String>> {
    let mut grouped: HashSet<usize> = HashSet::new();
    let mut groups = Vec::new();

    for i in 0..images.len() {
        if grouped.contains(&i) {
            continue;
        }
        let mut group = vec![images[i].0.clone()];

        for j in (i + 1)..images.len() {
            if grouped.contains(&j) {
                continue;
            }
            if cosine_similarity(&images[i].1, &images[j].1) >= DUPLICATE_THRESHOLD {
                group.push(images[j].0.clone());
                grouped.insert(j);
            }
        }

        if group.len() > 1 {
            grouped.insert(i);
            groups.push(group);
        }
    }
    groups
}

/// Returns the paths that should be removed: every member of each group except its leader.
///
/// # Arguments
/// * `images` - A slice of tuples containing image paths and their embeddings.
///
/// # Returns
/// * `Vec<String>` - A vector of image paths that are considered duplicates and should be removed.
pub fn paths_to_remove(images: &[Embedded]) -> Vec<String> {
    find_groups(images)
        .into_iter()
        .flat_map(|group| group.into_iter().skip(1))
        .collect()
}
