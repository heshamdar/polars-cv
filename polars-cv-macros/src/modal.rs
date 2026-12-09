//! `#[derive(Ops)]` and `#[derive(Resolve)]`: the engine enums are the typed
//! op catalogue (see `view_buffer::mode`).
//!
//! A type deriving these is generic over its mode, the first type parameter
//! (`enum ImageOpKind<M: Mode = Exec>`). A field whose type names that
//! parameter (`M::V<u32>`, `Option<M::L<u32>>`, `RasterSize<M>`) changes with
//! the mode; any other field is the same in every mode.

use proc_macro2::TokenStream as TokenStream2;
use quote::{format_ident, quote};
use syn::ext::IdentExt as _;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::{spanned::Spanned, Attribute, Data, DeriveInput, Expr, Fields, Ident, Type};

use crate::doc_of;

/// The mode parameter: the first type parameter.
fn mode_param(input: &DeriveInput) -> syn::Result<Ident> {
    input
        .generics
        .type_params()
        .next()
        .map(|p| p.ident.clone())
        .ok_or_else(|| {
            syn::Error::new(
                input.span(),
                "a moded op type is generic over its mode: `enum X<M: Mode = Exec>`",
            )
        })
}

/// Whether `ty` names the mode parameter anywhere.
fn names_mode(ty: &Type, mode: &Ident) -> bool {
    struct Finder<'a> {
        mode: &'a Ident,
        found: bool,
    }
    impl<'ast> Visit<'ast> for Finder<'_> {
        fn visit_ident(&mut self, i: &'ast Ident) {
            if i == self.mode {
                self.found = true;
            }
        }
    }
    let mut f = Finder { mode, found: false };
    f.visit_type(ty);
    f.found
}

/// `ty` with the mode parameter replaced by `Wire`.
fn wire_type(ty: &Type, mode: &Ident) -> Type {
    struct Replace<'a> {
        mode: &'a Ident,
    }
    impl VisitMut for Replace<'_> {
        fn visit_type_mut(&mut self, ty: &mut Type) {
            if let Type::Path(tp) = ty {
                if tp.qself.is_none()
                    && tp
                        .path
                        .segments
                        .first()
                        .is_some_and(|s| s.ident == *self.mode)
                {
                    let rest: Vec<_> = tp.path.segments.iter().skip(1).cloned().collect();
                    if rest.is_empty() {
                        *ty = syn::parse_quote!(::view_buffer::mode::Wire);
                        return;
                    }
                    let mut rest_tokens = TokenStream2::new();
                    for (i, seg) in rest.iter().enumerate() {
                        if i > 0 {
                            rest_tokens.extend(quote!(::));
                        }
                        let mut seg = seg.clone();
                        self.visit_path_segment_mut(&mut seg);
                        rest_tokens.extend(quote!(#seg));
                    }
                    *ty = syn::parse_quote!(
                        <::view_buffer::mode::Wire as ::view_buffer::mode::Mode>::#rest_tokens
                    );
                    return;
                }
            }
            syn::visit_mut::visit_type_mut(self, ty);
        }
    }
    let mut ty = ty.clone();
    Replace { mode }.visit_type_mut(&mut ty);
    ty
}

/// Whether `ty` is written `Option<...>`: an optional field (absent on the
/// wire means `None`).
fn is_option(ty: &Type) -> bool {
    matches!(ty, Type::Path(tp) if tp.qself.is_none()
        && tp.path.segments.last().is_some_and(|s| s.ident == "Option"))
}

/// The type with the mode parameter set to `mode_ty`, as `Name<Wire>`.
fn with_mode(input: &DeriveInput, mode_ty: TokenStream2) -> TokenStream2 {
    let name = &input.ident;
    quote!(#name<#mode_ty>)
}

/// `#[derive(Resolve)]`: `X<Wire>` → `X<Exec>`, field by field.
pub fn derive_resolve(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let mode = mode_param(input)?;
    let wire = with_mode(input, quote!(::view_buffer::mode::Wire));
    let exec = with_mode(input, quote!(::view_buffer::mode::Exec));
    let name = &input.ident;
    let convert = |fields: &Fields, ctor: TokenStream2| -> TokenStream2 {
        match fields {
            Fields::Unit => quote! { Self::Exec::#ctor },
            Fields::Named(named) => {
                let values = named.named.iter().map(|f| {
                    let id = f.ident.as_ref().unwrap();
                    if names_mode(&f.ty, &mode) {
                        quote! {
                            #id: ::view_buffer::mode::Resolve::resolve(#id, values)
                                .map_err(|e| ::view_buffer::mode::Values::in_field(
                                    values, ::core::stringify!(#id), e))?
                        }
                    } else {
                        quote! { #id: ::core::clone::Clone::clone(#id) }
                    }
                });
                quote! { #name::#ctor { #(#values),* } }
            }
            Fields::Unnamed(unnamed) => {
                let values = unnamed.unnamed.iter().enumerate().map(|(i, f)| {
                    let id = format_ident!("f{i}");
                    if names_mode(&f.ty, &mode) {
                        quote! { ::view_buffer::mode::Resolve::resolve(#id, values)? }
                    } else {
                        quote! { ::core::clone::Clone::clone(#id) }
                    }
                });
                quote! { #name::#ctor(#(#values),*) }
            }
        }
    };
    let pattern = |fields: &Fields, ctor: TokenStream2| -> TokenStream2 {
        match fields {
            Fields::Unit => quote! { #name::#ctor },
            Fields::Named(named) => {
                let ids = named.named.iter().map(|f| f.ident.clone().unwrap());
                quote! { #name::#ctor { #(#ids),* } }
            }
            Fields::Unnamed(unnamed) => {
                let ids = (0..unnamed.unnamed.len()).map(|i| format_ident!("f{i}"));
                quote! { #name::#ctor(#(#ids),*) }
            }
        }
    };
    let body = match &input.data {
        Data::Enum(data) => {
            let arms = data.variants.iter().map(|v| {
                let ident = &v.ident;
                let pat = pattern(&v.fields, quote!(#ident));
                let out = match &v.fields {
                    Fields::Unit => quote! { #name::#ident },
                    _ => convert(&v.fields, quote!(#ident)),
                };
                quote! { #pat => #out, }
            });
            quote! {
                #[allow(unused_variables)]
                match self { #(#arms)* }
            }
        }
        Data::Struct(data) => {
            let pat = match &data.fields {
                Fields::Named(named) => {
                    let ids = named.named.iter().map(|f| f.ident.clone().unwrap());
                    quote! { #name { #(#ids),* } }
                }
                Fields::Unnamed(unnamed) => {
                    let ids = (0..unnamed.unnamed.len()).map(|i| format_ident!("f{i}"));
                    quote! { #name(#(#ids),*) }
                }
                Fields::Unit => quote! { #name },
            };
            let out = match &data.fields {
                // A struct is a wrapper (`ImageOp { kind }`), never a wire op:
                // an op is an enum variant, whose fields are its parameters.
                // So its field names no parameter and stays out of messages.
                Fields::Named(named) => {
                    let values = named.named.iter().map(|f| {
                        let id = f.ident.as_ref().unwrap();
                        if names_mode(&f.ty, &mode) {
                            quote! {
                                #id: ::view_buffer::mode::Resolve::resolve(#id, values)?
                            }
                        } else {
                            quote! { #id: ::core::clone::Clone::clone(#id) }
                        }
                    });
                    quote! { #name { #(#values),* } }
                }
                Fields::Unnamed(unnamed) => {
                    let values = unnamed.unnamed.iter().enumerate().map(|(i, f)| {
                        let id = format_ident!("f{i}");
                        if names_mode(&f.ty, &mode) {
                            quote! { ::view_buffer::mode::Resolve::resolve(#id, values)? }
                        } else {
                            quote! { ::core::clone::Clone::clone(#id) }
                        }
                    });
                    quote! { #name(#(#values),*) }
                }
                Fields::Unit => quote! { #name },
            };
            quote! {
                #[allow(unused_variables)]
                let #pat = self;
                #out
            }
        }
        Data::Union(_) => return Err(syn::Error::new(input.span(), "no unions")),
    };
    Ok(quote! {
        impl ::view_buffer::mode::Resolve for #wire {
            type Exec = #exec;
            fn resolve<V: ::view_buffer::mode::Values>(
                &self,
                values: &V,
            ) -> ::core::result::Result<Self::Exec, V::Error> {
                ::core::result::Result::Ok({ #body })
            }
        }
    })
}

struct OpAttrs {
    name: Option<String>,
    python: Option<String>,
    /// A `Visibility` variant; `None` is `Public`.
    visibility: Option<Ident>,
    /// The public op this `LazyOnly` op is the masked form of.
    mask_of: Option<String>,
    sample: Option<TokenStream2>,
}

fn op_attrs(attrs: &[Attribute]) -> syn::Result<OpAttrs> {
    let mut out = OpAttrs {
        name: None,
        python: None,
        visibility: None,
        mask_of: None,
        sample: None,
    };
    for attr in attrs.iter().filter(|a| a.path().is_ident("op")) {
        attr.parse_nested_meta(|m| {
            if m.path.is_ident("sample") {
                let value = m.value()?;
                let group: proc_macro2::Group = value.parse()?;
                out.sample = Some(quote!(#group));
                return Ok(());
            }
            if m.path.is_ident("visibility") {
                // A variant name, so the compiler checks it against the enum.
                out.visibility = Some(m.value()?.parse()?);
                return Ok(());
            }
            let value: syn::LitStr = m.value()?.parse()?;
            if m.path.is_ident("name") {
                out.name = Some(value.value());
            } else if m.path.is_ident("python") {
                out.python = Some(value.value());
            } else if m.path.is_ident("mask_of") {
                out.mask_of = Some(value.value());
            } else {
                return Err(
                    m.error("unknown #[op] key (name, python, visibility, mask_of, sample)")
                );
            }
            Ok(())
        })?;
    }
    Ok(out)
}

fn param_default(attrs: &[Attribute]) -> syn::Result<Option<Expr>> {
    let mut default = None;
    for attr in attrs.iter().filter(|a| a.path().is_ident("param")) {
        attr.parse_nested_meta(|m| {
            if m.path.is_ident("default") {
                default = Some(m.value()?.parse()?);
            } else {
                return Err(m.error("unknown #[param] key (default)"));
            }
            Ok(())
        })?;
    }
    Ok(default)
}

/// `#[derive(Ops)]`: each variant carrying `#[op(name = ...)]` is one wire
/// op. A variant without it is engine-internal (fusion's output, say): it has
/// no wire form, and the wire never produces it.
///
/// A family with per-row values is generic over its mode, and its `Wire`
/// form is the wire's. A family with none (the sources and sinks: every
/// field a `Literal` or a plain setting) has no type parameter and is its
/// own wire form; there is nothing to resolve.
pub fn derive_ops(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let mode = input.generics.type_params().next().map(|p| p.ident.clone());
    let name = &input.ident;
    let wire = match &mode {
        Some(_) => with_mode(input, quote!(::view_buffer::mode::Wire)),
        None => quote!(#name),
    };
    // A struct is one op: the same generation over a single "variant" whose
    // attributes are the struct's and whose constructor is the struct itself.
    let variants: Vec<(Option<&Ident>, &[Attribute], &Fields)> = match &input.data {
        Data::Enum(data) => data
            .variants
            .iter()
            .map(|v| (Some(&v.ident), v.attrs.as_slice(), &v.fields))
            .collect(),
        Data::Struct(data) => vec![(None, input.attrs.as_slice(), &data.fields)],
        Data::Union(_) => {
            return Err(syn::Error::new(
                input.span(),
                "#[derive(Ops)] needs an enum or struct",
            ))
        }
    };

    let mut names = Vec::new();
    let mut from_arms = Vec::new();
    let mut name_arms = Vec::new();
    let mut fields_arms = Vec::new();
    let mut visit_arms = Vec::new();
    let mut bind_arms = Vec::new();
    let mut descs = Vec::new();
    let mut samples = Vec::new();

    for &(ident, v_attrs, v_fields) in &variants {
        // `Name::Variant` for an enum, `Name` for a struct.
        let path = match ident {
            Some(ident) => quote!(#name::#ident),
            None => quote!(#name),
        };
        let span = ident.map_or_else(|| input.span(), |i| i.span());
        let attrs = op_attrs(v_attrs)?;
        let Some(wire_name) = attrs.name else {
            if attrs.sample.is_some() || attrs.python.is_some() || ident.is_none() {
                return Err(syn::Error::new(
                    span,
                    "#[op(...)] keys need a `name`: a variant without one is engine-internal",
                ));
            }
            let pat = match v_fields {
                Fields::Unit => quote!(#path),
                Fields::Named(_) => quote!(#path { .. }),
                Fields::Unnamed(_) => quote!(#path(..)),
            };
            name_arms.push(quote! { #pat => ::core::option::Option::None, });
            fields_arms.push(quote! { #pat => ::core::option::Option::None, });
            visit_arms.push(quote! { #pat => {} });
            bind_arms.push(quote! { #pat => {} });
            continue;
        };
        let doc = doc_of(v_attrs);
        if doc.is_empty() {
            return Err(syn::Error::new(
                span,
                "a wire op needs a doc comment: it is the generated Python docstring",
            ));
        }
        let Some(sample) = attrs.sample else {
            return Err(syn::Error::new(
                span,
                "a wire op needs `#[op(sample = {...})]`: one valid instance, which the \
                 registry-driven tests cover it with",
            ));
        };
        let named: Vec<&syn::Field> = match v_fields {
            Fields::Unit => Vec::new(),
            Fields::Named(n) => n.named.iter().collect(),
            Fields::Unnamed(_) => {
                return Err(syn::Error::new(
                    span,
                    "a wire op has named fields: the wire names each parameter",
                ))
            }
        };
        let python = attrs.python.unwrap_or_else(|| wire_name.clone());
        let visibility = attrs
            .visibility
            .unwrap_or_else(|| Ident::new("Public", proc_macro2::Span::call_site()));
        // A masked form reads a mask node, so it is lazy-only, and it has no
        // method of its own: its base op's lazy method reaches it.
        if attrs.mask_of.is_some() && visibility != "LazyOnly" {
            return Err(syn::Error::new(
                span,
                "#[op(mask_of = ...)] is a masked form: it is `visibility = LazyOnly`",
            ));
        }
        let mask_of = match &attrs.mask_of {
            Some(base) => quote!(::core::option::Option::Some(#base)),
            None => quote!(::core::option::Option::None),
        };
        let field_names: Vec<String> = named
            .iter()
            .map(|f| f.ident.as_ref().unwrap().unraw().to_string())
            .collect();
        let ids: Vec<&Ident> = named.iter().map(|f| f.ident.as_ref().unwrap()).collect();

        let mut field_descs = Vec::new();
        let mut takes = Vec::new();
        let mut puts = Vec::new();
        let mut visits = Vec::new();
        let mut binds = Vec::new();
        for f in &named {
            let id = f.ident.as_ref().unwrap();
            // `r#where` is the wire's `where`.
            let fname = id.unraw().to_string();
            let fdoc = doc_of(&f.attrs);
            if fdoc.is_empty() {
                return Err(syn::Error::new(
                    f.span(),
                    format!("field `{fname}` needs a doc comment: it is the generated Args: entry"),
                ));
            }
            let wty = match &mode {
                Some(mode) => wire_type(&f.ty, mode),
                None => f.ty.clone(),
            };
            let declared = param_default(&f.attrs)?;
            if declared.is_some() && is_option(&f.ty) {
                return Err(syn::Error::new(
                    f.span(),
                    format!(
                        "field `{fname}` is optional and declares a default: absent would \
                         mean both `None` and the default"
                    ),
                ));
            }
            let default = match &declared {
                Some(expr) => {
                    quote! { ::core::option::Option::Some(::serde_json::Value::from(#expr)) }
                }
                None => quote! { ::core::option::Option::None },
            };
            field_descs.push(quote! {
                ::view_buffer::mode::FieldDesc {
                    name: #fname,
                    doc: #fdoc,
                    default: #default,
                    ty: <#wty as ::view_buffer::mode::FieldType>::describe(),
                }
            });
            if is_option(&f.ty) {
                takes.push(quote! {
                    let #id: #wty = ::view_buffer::mode::take_field(&mut fields, #fname)?;
                });
                puts.push(quote! {
                    if let ::core::option::Option::Some(value) = #id {
                        map.insert(#fname.into(), ::serde_json::to_value(value)
                            .expect("an op field serializes"));
                    }
                });
            } else {
                // Absent: the declared default, parsed as the field (the same
                // value the Python signature shows), else a missing field.
                let absent = match &declared {
                    Some(expr) => quote! {
                        ::view_buffer::mode::default_field(#fname, ::serde_json::Value::from(#expr))
                    },
                    None => quote! {
                        ::core::result::Result::Err(::view_buffer::mode::missing_field(#fname))
                    },
                };
                takes.push(quote! {
                    let #id: #wty = match ::view_buffer::mode::take_field(&mut fields, #fname)? {
                        ::core::option::Option::Some(value) => value,
                        ::core::option::Option::None => #absent?,
                    };
                });
                puts.push(quote! {
                    map.insert(#fname.into(), ::serde_json::to_value(#id)
                        .expect("an op field serializes"));
                });
            }
            visits.push(quote! {
                ::view_buffer::mode::FieldType::visit_inputs(#id, &mut |input| f(#fname, input));
            });
            binds.push(quote! {
                ::view_buffer::mode::FieldType::bind_this(#id, planned)
                    .map_err(|e| format!("{}: {}", #fname, e))?;
            });
        }

        let (pat, ctor) = if named.is_empty() {
            match v_fields {
                Fields::Unit => (quote!(#path), quote!(#path)),
                _ => (quote!(#path {}), quote!(#path {})),
            }
        } else {
            (quote!(#path { #(#ids),* }), quote!(#path { #(#ids),* }))
        };

        let rest = match v_fields {
            Fields::Unit => quote!(#path),
            _ => quote!(#path { .. }),
        };
        names.push(wire_name.clone());
        from_arms.push(quote! {
            #wire_name => ::core::option::Option::Some((|| {
                let mut fields = match fields {
                    ::serde_json::Value::Object(map) => map,
                    other => return ::core::result::Result::Err(
                        format!("an op's fields are an object, got {other}")),
                };
                #(#takes)*
                ::view_buffer::mode::refuse_unknown_fields(&fields, &[#(#field_names),*])?;
                ::core::result::Result::Ok(#ctor)
            })()),
        });
        name_arms.push(quote! { #rest => ::core::option::Option::Some(#wire_name), });
        fields_arms.push(quote! {
            #[allow(unused_variables)]
            #pat => {
                #[allow(unused_mut)]
                let mut map = ::serde_json::Map::new();
                #(#puts)*
                ::core::option::Option::Some(map)
            }
        });
        visit_arms.push(quote! {
            #[allow(unused_variables)]
            #pat => { #(#visits)* }
        });
        bind_arms.push(quote! {
            #[allow(unused_variables)]
            #pat => { #(#binds)* }
        });
        descs.push(quote! {
            ::view_buffer::mode::OpDesc {
                name: #wire_name,
                python: #python,
                visibility: ::view_buffer::mode::Visibility::#visibility,
                mask_of: #mask_of,
                doc: #doc,
                fields: ::std::vec![#(#field_descs),*],
            }
        });
        samples.push(quote! {
            Self::from_wire(#wire_name, ::serde_json::json!(#sample))
                .expect("registered")
                .unwrap_or_else(|e| panic!("sample for '{}': {e}", #wire_name))
        });
    }

    let family_doc = doc_of(&input.attrs);
    Ok(quote! {
        impl #wire {
            /// The family's own doc comment (a source or sink family's is the
            /// generated `source()`/`sink()` docstring).
            pub const FAMILY_DOC: &'static str = #family_doc;

            /// Every wire op name this family defines.
            pub const WIRE_NAMES: &'static [&'static str] = &[#(#names),*];

            /// The op `name` from its wire fields (the object without
            /// `"op"`); `None` when this family has no op `name`.
            pub fn from_wire(
                name: &str,
                fields: ::serde_json::Value,
            ) -> ::core::option::Option<::core::result::Result<Self, ::std::string::String>> {
                match name {
                    #(#from_arms)*
                    _ => ::core::option::Option::None,
                }
            }

            /// The op's wire name; `None` for an engine-internal variant.
            pub fn wire_name(&self) -> ::core::option::Option<&'static str> {
                match self { #(#name_arms)* }
            }

            /// The op's wire fields (without `"op"`), an absent optional
            /// field left out; `None` for an engine-internal variant.
            pub fn wire_fields(
                &self,
            ) -> ::core::option::Option<::serde_json::Map<::std::string::String, ::serde_json::Value>>
            {
                match self { #(#fields_arms)* }
            }

            /// Call `f(field, input)` for every row input a field reads.
            #[allow(unused_variables)]
            pub fn visit_inputs(
                &self,
                f: &mut dyn FnMut(&'static str, ::view_buffer::mode::RowInput),
            ) {
                match self { #(#visit_arms)* }
            }

            /// Bind every field's `this` parameters over what the planner
            /// knows of the op's input (`FieldType::bind_this`).
            #[allow(unused_variables)]
            pub fn bind_this(
                &mut self,
                planned: &::view_buffer::mode::PlannedThis<'_>,
            ) -> ::core::result::Result<(), ::std::string::String> {
                match self { #(#bind_arms)* }
                ::core::result::Result::Ok(())
            }

            /// Every op's catalogue entry, in declaration order.
            pub fn catalog() -> ::std::vec::Vec<::view_buffer::mode::OpDesc> {
                ::std::vec![#(#descs),*]
            }

            /// One valid instance of every op, in declaration order.
            pub fn samples() -> ::std::vec::Vec<Self> {
                ::std::vec![#(#samples),*]
            }
        }

        impl ::view_buffer::mode::WireOps for #wire {
            fn from_wire(
                name: &str,
                fields: ::serde_json::Value,
            ) -> ::core::option::Option<::core::result::Result<Self, ::std::string::String>> {
                Self::from_wire(name, fields)
            }
            fn wire_name(&self) -> ::core::option::Option<&'static str> {
                Self::wire_name(self)
            }
            fn wire_fields(
                &self,
            ) -> ::core::option::Option<::serde_json::Map<::std::string::String, ::serde_json::Value>>
            {
                Self::wire_fields(self)
            }
            fn visit_inputs(
                &self,
                f: &mut dyn FnMut(&'static str, ::view_buffer::mode::RowInput),
            ) {
                Self::visit_inputs(self, f)
            }
            fn bind_this(
                &mut self,
                planned: &::view_buffer::mode::PlannedThis<'_>,
            ) -> ::core::result::Result<(), ::std::string::String> {
                Self::bind_this(self, planned)
            }
            fn catalog() -> ::std::vec::Vec<::view_buffer::mode::OpDesc> {
                Self::catalog()
            }
        }
    })
}

#[cfg(test)]
mod tests {
    //! The derives over token streams: what a representative family expands
    //! to, and the message of every refusal.

    use super::{derive_ops, derive_resolve};
    use syn::{parse_quote, DeriveInput};

    /// The expansion as text with all whitespace removed (inside string
    /// literals too), so an assertion reads as the code it expects whatever
    /// the token spacing.
    fn dense(tokens: proc_macro2::TokenStream) -> String {
        // It parses as items: an expansion that is not Rust fails here.
        let file: syn::File = syn::parse2(tokens).expect("the expansion is a list of items");
        quote::quote!(#file)
            .to_string()
            .split_whitespace()
            .collect()
    }

    fn family() -> DeriveInput {
        parse_quote! {
            /// The test family.
            enum Demo<M: Mode = Exec> {
                /// Resize the image.
                #[op(name = "resize", python = "resize_to", sample = {"height": 4})]
                Resize {
                    /// Target height.
                    height: M::V<u32>,
                    /// The filter.
                    #[param(default = "lanczos3")]
                    filter: M::V<FilterType>,
                    /// An optional border.
                    border: Option<M::L<u32>>,
                    /// A setting the mode does not change.
                    exact: bool,
                },
                /// Flip it.
                #[op(name = "flip", visibility = LazyOnly, mask_of = "resize", sample = {})]
                Flip,
                Fused(u8),
            }
        }
    }

    #[test]
    fn ops_expands_a_family() {
        let out = dense(derive_ops(&family()).unwrap());
        // The impls are on the wire form.
        assert!(
            out.contains("implDemo<::view_buffer::mode::Wire>{"),
            "{out}"
        );
        assert!(out.contains("impl::view_buffer::mode::WireOpsforDemo<::view_buffer::mode::Wire>"));
        assert!(
            out.contains(r#"FAMILY_DOC:&'staticstr="Thetestfamily.""#),
            "{out}"
        );
        // Only the variants with a wire name are wire ops, in order.
        assert!(
            out.contains(r#"WIRE_NAMES:&'static[&'staticstr]=&["resize","flip"]"#),
            "{out}"
        );
        // A mode-dependent field is read as its wire type.
        assert!(out.contains(
            r#"letheight:<::view_buffer::mode::Wireas::view_buffer::mode::Mode>::V<u32>=match::view_buffer::mode::take_field(&mutfields,"height")?"#
        ), "{out}");
        // A required field absent is an error; a defaulted one its default.
        assert!(out.contains(r#"::view_buffer::mode::missing_field("height")"#));
        assert!(out.contains(
            r#"::view_buffer::mode::default_field("filter",::serde_json::Value::from("lanczos3"))"#
        ));
        // An optional field is absent as `None`, and left out when written.
        assert!(out.contains(r#"=::view_buffer::mode::take_field(&mutfields,"border")?;"#));
        assert!(out.contains("iflet::core::option::Option::Some(value)=border"));
        // Unknown fields are refused against the full field list.
        assert!(out
            .contains(r#"refuse_unknown_fields(&fields,&["height","filter","border","exact"])?"#));
        // The catalogue entry: names, visibility, the masked form's base.
        assert!(out.contains(r#"name:"resize",python:"resize_to",visibility:::view_buffer::mode::Visibility::Public,mask_of:::core::option::Option::None"#), "{out}");
        assert!(out.contains(r#"name:"flip",python:"flip",visibility:::view_buffer::mode::Visibility::LazyOnly,mask_of:::core::option::Option::Some("resize")"#));
        // The engine-internal variant has no wire form.
        assert!(out.contains("Demo::Fused(..)=>::core::option::Option::None,"));
        // The sample is built through the wire.
        assert!(out.contains(r#"Self::from_wire("resize",::serde_json::json!({"height":4}))"#));
    }

    #[test]
    fn ops_expands_a_family_with_no_mode_as_its_own_wire_form() {
        let input: DeriveInput = parse_quote! {
            /// Sinks.
            enum Sink {
                /// PNG bytes.
                #[op(name = "png", sample = {})]
                Png,
            }
        };
        let out = dense(derive_ops(&input).unwrap());
        assert!(
            out.contains("implSink{") && out.contains("WireOpsforSink{"),
            "{out}"
        );
    }

    #[test]
    fn resolve_expands_field_by_field() {
        let out = dense(derive_resolve(&family()).unwrap());
        assert!(out.contains(
            "impl::view_buffer::mode::ResolveforDemo<::view_buffer::mode::Wire>{typeExec=Demo<::view_buffer::mode::Exec>;"
        ), "{out}");
        // A mode-dependent field resolves, naming itself in an error; any
        // other field is cloned.
        assert!(out.contains("height:::view_buffer::mode::Resolve::resolve(height,values)"));
        assert!(out.contains("::core::stringify!(height)"));
        assert!(
            out.contains("exact:::core::clone::Clone::clone(exact)"),
            "{out}"
        );
    }

    /// The message `derive` refuses `input` with.
    fn refusal(
        derive: fn(&DeriveInput) -> syn::Result<proc_macro2::TokenStream>,
        input: DeriveInput,
    ) -> String {
        derive(&input)
            .expect_err("the derive accepted it")
            .to_string()
    }

    #[test]
    fn ops_refuses_an_unknown_param_key() {
        // `positional` was a key once: which parameters are positional is
        // derived from which are required, and declaring it is refused.
        for key in [quote::quote!(positional), quote::quote!(defualt = 1)] {
            let message = refusal(
                derive_ops,
                parse_quote! {
                    enum Demo<M: Mode = Exec> {
                        /// An op.
                        #[op(name = "op", sample = {})]
                        Op {
                            /// A field.
                            #[param(#key)]
                            a: M::V<u32>,
                        },
                    }
                },
            );
            assert_eq!(message, "unknown #[param] key (default)");
        }
    }

    #[test]
    fn ops_refuses_an_optional_field_with_a_default() {
        let message = refusal(
            derive_ops,
            parse_quote! {
                enum Demo<M: Mode = Exec> {
                    /// An op.
                    #[op(name = "op", sample = {})]
                    Op {
                        /// A field.
                        #[param(default = 3)]
                        r#where: Option<M::V<u32>>,
                    },
                }
            },
        );
        assert_eq!(
            message,
            "field `where` is optional and declares a default: absent would mean both \
             `None` and the default"
        );
    }

    #[test]
    fn ops_refuses_an_unknown_op_key() {
        let message = refusal(
            derive_ops,
            parse_quote! {
                enum Demo {
                    /// An op.
                    #[op(name = "op", alias = "other", sample = {})]
                    Op,
                }
            },
        );
        assert_eq!(
            message,
            "unknown #[op] key (name, python, visibility, mask_of, sample)"
        );
    }

    #[test]
    fn ops_refuses_op_keys_without_a_name() {
        const MESSAGE: &str =
            "#[op(...)] keys need a `name`: a variant without one is engine-internal";
        let sample: DeriveInput = parse_quote! {
            enum Demo {
                /// An op.
                #[op(sample = {})]
                Op,
            }
        };
        let python: DeriveInput = parse_quote! {
            enum Demo {
                /// An op.
                #[op(python = "op")]
                Op,
            }
        };
        // A struct is one op, so it always needs its name.
        let a_struct: DeriveInput = parse_quote! {
            /// An op.
            struct Demo {
                /// A field.
                a: u32,
            }
        };
        for input in [sample, python, a_struct] {
            assert_eq!(refusal(derive_ops, input), MESSAGE);
        }
    }

    #[test]
    fn ops_refuses_a_wire_op_without_a_doc_comment() {
        let message = refusal(
            derive_ops,
            parse_quote! {
                enum Demo {
                    #[op(name = "op", sample = {})]
                    Op,
                }
            },
        );
        assert_eq!(
            message,
            "a wire op needs a doc comment: it is the generated Python docstring"
        );
    }

    #[test]
    fn ops_refuses_a_wire_op_without_a_sample() {
        let message = refusal(
            derive_ops,
            parse_quote! {
                enum Demo {
                    /// An op.
                    #[op(name = "op")]
                    Op,
                }
            },
        );
        assert_eq!(
            message,
            "a wire op needs `#[op(sample = {...})]`: one valid instance, which the \
             registry-driven tests cover it with"
        );
    }

    #[test]
    fn ops_refuses_a_wire_op_with_unnamed_fields() {
        let message = refusal(
            derive_ops,
            parse_quote! {
                enum Demo {
                    /// An op.
                    #[op(name = "op", sample = {})]
                    Op(u32),
                }
            },
        );
        assert_eq!(
            message,
            "a wire op has named fields: the wire names each parameter"
        );
    }

    #[test]
    fn ops_refuses_a_masked_form_that_is_not_lazy_only() {
        for visibility in [quote::quote!(), quote::quote!(visibility = Internal,)] {
            let message = refusal(
                derive_ops,
                parse_quote! {
                    enum Demo {
                        /// An op.
                        #[op(name = "op", #visibility mask_of = "base", sample = {})]
                        Op,
                    }
                },
            );
            assert_eq!(
                message,
                "#[op(mask_of = ...)] is a masked form: it is `visibility = LazyOnly`"
            );
        }
    }

    #[test]
    fn ops_refuses_a_field_without_a_doc_comment() {
        let message = refusal(
            derive_ops,
            parse_quote! {
                enum Demo {
                    /// An op.
                    #[op(name = "op", sample = {})]
                    Op { height: u32 },
                }
            },
        );
        assert_eq!(
            message,
            "field `height` needs a doc comment: it is the generated Args: entry"
        );
    }

    #[test]
    fn ops_refuses_a_union() {
        let message = refusal(derive_ops, parse_quote!(union Demo { a: u32 }));
        assert_eq!(message, "#[derive(Ops)] needs an enum or struct");
    }

    #[test]
    fn resolve_refuses_a_type_with_no_mode_parameter() {
        let message = refusal(
            derive_resolve,
            parse_quote!(
                enum Demo {
                    A,
                }
            ),
        );
        assert_eq!(
            message,
            "a moded op type is generic over its mode: `enum X<M: Mode = Exec>`"
        );
    }

    #[test]
    fn resolve_refuses_a_union() {
        let message = refusal(derive_resolve, parse_quote!(union Demo<M> { a: u32 }));
        assert_eq!(message, "no unions");
    }
}
