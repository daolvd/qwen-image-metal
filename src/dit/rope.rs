use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub context_start: usize,
    /// `< 0` for text (causal), `>= 0` for image index (`refs.len()` is target latent)
    pub image_index: isize,
}

#[derive(Clone, Debug)]
pub struct QwenImage21Layout {
    pub segments: Vec<Segment>,
    pub positions: Vec<[f32; 3]>,
    pub prefix_length: usize,
}

impl QwenImage21Layout {
    pub fn build(
        text_length: usize,
        image_slots: &[i32],
        image_shapes: &[(usize, usize)], // (height, width)
    ) -> Result<Self> {
        ensure!(
            !image_shapes.is_empty() && (image_slots.is_empty() || image_slots.len() == text_length),
            "Qwen Image 2.1: invalid image token layout"
        );

        let mut layout = Self {
            segments: Vec::new(),
            positions: Vec::new(),
            prefix_length: 0,
        };
        let mut position: isize = 0;
        let mut next_image: usize = 0;

        let append_image = |layout: &mut Self,
                            index: usize,
                            context_start: usize,
                            position: &mut isize| {
            let (height, width) = image_shapes[index];
            let start = layout.positions.len();
            layout.segments.push(Segment {
                start,
                end: start + height * width,
                context_start,
                image_index: index as isize,
            });
            let h_off = (height - height / 2) as isize;
            let w_off = (width - width / 2) as isize;
            for h in 0..height {
                for w in 0..width {
                    layout.positions.push([
                        *position as f32,
                        (h as isize - h_off) as f32,
                        (w as isize - w_off) as f32,
                    ]);
                }
            }
            *position += height.max(width) as isize;
        };

        let mut i = 0;
        while i < text_length {
            let tag = if image_slots.is_empty() { 0 } else { image_slots[i] };
            let begin = i;
            i += 1;
            while i < text_length && (if image_slots.is_empty() { 0 } else { image_slots[i] }) == tag {
                i += 1;
            }
            if tag != 0 {
                ensure!(
                    tag == (next_image + 1) as i32
                        && next_image + 1 < image_shapes.len()
                        && (i - begin) * 4 == image_shapes[next_image].0 * image_shapes[next_image].1,
                    "Qwen Image 2.1: vision slots and reference latents must have matching sizes"
                );
                append_image(&mut layout, next_image, begin, &mut position);
                next_image += 1;
            } else {
                let start = layout.positions.len();
                layout.segments.push(Segment {
                    start,
                    end: start + i - begin,
                    context_start: begin,
                    image_index: -1,
                });
                for _j in begin..i {
                    let p = position as f32;
                    layout.positions.push([p, p, p]);
                    position += 1;
                }
            }
        }
        ensure!(
            next_image + 1 == image_shapes.len(),
            "Qwen Image 2.1: missing reference image slots"
        );
        layout.prefix_length = layout.positions.len();
        append_image(&mut layout, next_image, text_length, &mut position);
        Ok(layout)
    }
}

fn rope_frequencies(dim: usize, theta: f32) -> Vec<f32> {
    assert!(dim.is_multiple_of(2));
    let half_dim = dim / 2;
    if half_dim == 1 {
        return vec![1.0f32];
    }
    let end = (dim as f32 - 2.0) / dim as f32;
    let step = end / (half_dim - 1) as f32;
    (0..half_dim)
        .map(|i| 1.0f32 / theta.powf(i as f32 * step))
        .collect()
}

/// Build `[tokens, 64]` `[cos, sin]` pairs matching `Rope::embed_nd(..., theta=10000, axes_dim={16,56,56})`.
pub fn build_cos_sin_pe(positions: &[[f32; 3]], theta: f32, axes_dim: [usize; 3]) -> Vec<[f32; 2]> {
    let omegas = [
        rope_frequencies(axes_dim[0], theta),
        rope_frequencies(axes_dim[1], theta),
        rope_frequencies(axes_dim[2], theta),
    ];
    let half_dim: usize = omegas.iter().map(Vec::len).sum();
    let mut pe = Vec::with_capacity(positions.len() * half_dim);
    for pos in positions {
        for (axis, omega) in omegas.iter().enumerate() {
            let coord = pos[axis];
            for &w in omega {
                let angle = coord * w;
                pe.push([angle.cos(), angle.sin()]);
            }
        }
    }
    pe
}
