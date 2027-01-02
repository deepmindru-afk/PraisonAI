//! Rust types to JSON Schema and to the owned types arguments decode into.

use proc_macro2::{TokenStream, TokenTree};
use quote::quote;
use syn::spanned::Spanned;
use syn::{Error, GenericArgument, PathArguments, Result, Type};

/// JSON Schema expression for a Rust type, evaluating to `serde_json::Value`.
///
/// Built-in primitive and collection types are mapped directly to JSON Schema.
/// User-defined types delegate to `macro_support::ParamSchema<T>`, which
/// generates a full schema when `praisonai`'s opt-in `schemars` feature is
/// enabled and `T: schemars::JsonSchema`, or falls back to `{}` otherwise.
pub(crate) fn schema_expr(ty: &Type, support: &TokenStream) -> TokenStream {
    let of = |name: &str| quote!(#support::serde_json::json!({ "type": #name }));
    match ty {
        Type::Group(t) => schema_expr(&t.elem, support),
        Type::Paren(t) => schema_expr(&t.elem, support),
        Type::Slice(t) => array_expr(&t.elem, support),
        Type::Array(t) => {
            let len = &t.len;
            let items = schema_expr(&t.elem, support);
            quote!(#support::serde_json::json!({
                "type": "array",
                "items": (#items),
                "minItems": (#len),
                "maxItems": (#len),
            }))
        }
        Type::Tuple(t) if !t.elems.is_empty() => {
            let len = t.elems.len();
            quote!(#support::serde_json::json!({
                "type": "array",
                "items": {},
                "minItems": #len,
                "maxItems": #len,
            }))
        }
        Type::Path(_) => {
            let Some((name, args)) = last_segment(ty) else {
                return fallback_expr(ty, support);
            };
            match (name.as_str(), args.as_slice()) {
                ("String" | "str" | "char" | "PathBuf", _) => of("string"),
                ("bool", _) => of("boolean"),
                ("f32" | "f64", _) => of("number"),
                ("i8" | "i16" | "i32" | "i64" | "i128" | "isize", _) => of("integer"),
                ("u8" | "u16" | "u32" | "u64" | "u128" | "usize", _) => {
                    quote!(#support::serde_json::json!({ "type": "integer", "minimum": 0 }))
                }
                ("Vec" | "VecDeque" | "HashSet" | "BTreeSet", [item, ..]) => {
                    array_expr(item, support)
                }
                ("HashMap" | "BTreeMap", [_, value, ..]) => {
                    let value = schema_expr(value, support);
                    quote!(#support::serde_json::json!({
                        "type": "object",
                        "additionalProperties": (#value),
                    }))
                }
                // serde_json's object type.
                ("Map", _) => of("object"),
                ("Box", [inner]) => schema_expr(inner, support),
                ("Option", [inner]) => {
                    let inner = schema_expr(inner, support);
                    quote!(#support::serde_json::json!({
                        "anyOf": [(#inner), { "type": "null" }],
                    }))
                }
                _ => fallback_expr(ty, support),
            }
        }
        _ => quote!(#support::serde_json::json!({})),
    }
}

fn array_expr(item: &Type, support: &TokenStream) -> TokenStream {
    let items = schema_expr(item, support);
    quote!(#support::serde_json::json!({
        "type": "array",
        "items": (#items),
    }))
}

fn fallback_expr(ty: &Type, support: &TokenStream) -> TokenStream {
    quote!({
        #[allow(unused_imports)]
        use #support::{FallbackParamSchema as _, SchemarsParamSchema as _};
        (&&#support::ParamSchema::<#ty>::new()).param_schema()
    })
}

/// The final name of a path type and its type arguments: `a::b::Vec<T>` gives
/// `("Vec", [T])`.
fn last_segment(ty: &Type) -> Option<(String, Vec<&Type>)> {
    let Type::Path(path) = ty else { return None };
    let segment = path.path.segments.last()?;
    let args = match &segment.arguments {
        PathArguments::AngleBracketed(args) => args
            .args
            .iter()
            .filter_map(|arg| match arg {
                GenericArgument::Type(ty) => Some(ty),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    Some((segment.ident.to_string(), args))
}

/// How one argument is decoded and handed to the function.
#[derive(Debug)]
pub(crate) struct Lowered {
    /// Whether the caller may leave the argument out (`Option<T>`).
    pub optional: bool,
    /// Owned type to deserialize, without the `Option`.
    pub decode: TokenStream,
    /// Turns the decoded variable into what the function takes.
    pub pass: Pass,
    /// Schema expression of the argument, without the `Option`, evaluating to
    /// `serde_json::Value`.
    pub schema: TokenStream,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Pass {
    /// `x`
    Value,
    /// `&x`
    Ref,
    /// `x.as_deref()`, for `Option<&str>` and `Option<&[T]>`
    AsDeref,
    /// `x.as_ref()`, for `Option<&T>`
    AsRef,
}

/// Work out how to decode an argument of this type.
pub(crate) fn lower(ty: &Type, support: &TokenStream) -> Result<Lowered> {
    let ty = peel(ty);
    if let Some((name, args)) = last_segment(ty) {
        if let ("Option", [inner]) = (name.as_str(), args.as_slice()) {
            let (decode, schema, borrowed) = owned(peel(inner), support)?;
            return Ok(Lowered {
                optional: true,
                decode,
                schema,
                pass: match borrowed {
                    None => Pass::Value,
                    Some(Borrowed::Unsized) => Pass::AsDeref,
                    Some(Borrowed::Sized) => Pass::AsRef,
                },
            });
        }
    }
    let (decode, schema, borrowed) = owned(ty, support)?;
    Ok(Lowered {
        optional: false,
        decode,
        schema,
        pass: if borrowed.is_some() {
            Pass::Ref
        } else {
            Pass::Value
        },
    })
}

enum Borrowed {
    /// `&str`, `&[T]`: decoded as `String`, `Vec<T>`.
    Unsized,
    /// `&T`
    Sized,
}

/// The owned type behind `ty`, its schema expression, and whether it was behind a `&`.
fn owned(ty: &Type, support: &TokenStream) -> Result<(TokenStream, TokenStream, Option<Borrowed>)> {
    let Type::Reference(reference) = ty else {
        reject_unsupported(ty)?;
        return Ok((quote!(#ty), schema_expr(ty, support), None));
    };
    if reference.mutability.is_some() {
        return Err(Error::new_spanned(
            ty,
            "a tool cannot take `&mut`: the model never sees the change. \
             Take the value and return the result",
        ));
    }
    let target = peel(&reference.elem);
    reject_unsupported(target)?;
    let (decode, borrowed) = match target {
        Type::Slice(slice) => {
            let item = &slice.elem;
            (quote!(::std::vec::Vec<#item>), Borrowed::Unsized)
        }
        Type::Path(path) if path.path.is_ident("str") => {
            (quote!(::std::string::String), Borrowed::Unsized)
        }
        _ => (quote!(#target), Borrowed::Sized),
    };
    Ok((decode, schema_expr(target, support), Some(borrowed)))
}

fn reject_unsupported(ty: &Type) -> Result<()> {
    if matches!(ty, Type::ImplTrait(_) | Type::TraitObject(_)) {
        return Err(Error::new(
            ty.span(),
            "a tool parameter needs a concrete type that implements `Deserialize`",
        ));
    }
    if borrows(quote!(#ty)) {
        return Err(Error::new_spanned(
            ty,
            "arguments are decoded into owned values: use `String` or `Vec<T>` here \
             (only `&str`, `&[T]`, `&T` and `Option` of those may be borrowed)",
        ));
    }
    Ok(())
}

/// Whether the type mentions a reference or a lifetime.
fn borrows(tokens: TokenStream) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Punct(p) => matches!(p.as_char(), '&' | '\''),
        TokenTree::Group(g) => borrows(g.stream()),
        _ => false,
    })
}

/// Strip parentheses and the invisible groups `macro_rules!` adds.
fn peel(ty: &Type) -> &Type {
    match ty {
        Type::Group(t) => peel(&t.elem),
        Type::Paren(t) => peel(&t.elem),
        _ => ty,
    }
}
