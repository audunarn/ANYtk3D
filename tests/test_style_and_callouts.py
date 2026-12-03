"""Retained mesh style/opacity, the refused section box, and text callouts."""
from __future__ import annotations

import tkinter as tk

import numpy as np
import pytest

from any3dview import MeshArrays
from anytk3d import Point3D, Tkinter3DCanvas


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('no display available for tkinter')
    root.withdraw()
    yield root
    root.destroy()


def triangle(lines=True):
    return MeshArrays(
        np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]),
        np.array([[0, 1, 2]], dtype=np.uint32),
        lines=np.array([[0, 1], [1, 2]], dtype=np.uint32) if lines else None,
    )


def viewer(root):
    canvas = Tkinter3DCanvas(root, width=320, height=240, bg='white')
    canvas.pack()
    canvas.set_top_view()
    return canvas


def primitives(canvas, handle, kind):
    obj = next(o for o in canvas.objects if o.get('handle') is handle)
    return [p for p in canvas._retained_mesh_primitives(obj) if p['kind'] == kind]


def test_style_changes_draw_options_without_rebuilding_geometry(root):
    canvas = viewer(root)
    handle = canvas.add_mesh_arrays(triangle(), color='#102030')
    before = primitives(canvas, handle, 'faces')[0]
    canvas.set_mesh_style(handle, color='#ff0000', lit=False, outline='#00ff00',
                          width=2.5, opacity=0.4)
    faces = primitives(canvas, handle, 'faces')[0]
    lines = primitives(canvas, handle, 'lines')[0]
    assert faces['colors'] == ['#ff0000'] and faces['lit'] is False
    assert faces['opacity'] == 0.4
    assert lines['color'] == '#00ff00' and lines['width'] == 2.5
    assert faces['vertices'] is before['vertices']
    assert handle.mesh.triangle_count == 1
    canvas.set_mesh_opacity(handle, 1.0)
    assert primitives(canvas, handle, 'faces')[0]['opacity'] == 1.0
    canvas.redraw()


@pytest.mark.parametrize('style, error', [
    ({'opacity': 1.5}, ValueError),
    ({'opacity': float('nan')}, ValueError),
    ({'opacity': True}, TypeError),
    ({'width': 0.25}, ValueError),
    ({'width': '2'}, TypeError),
    ({'lit': 1}, TypeError),
    ({'color': 'not-a-colour'}, ValueError),
    ({'outline': 3}, TypeError),
])
def test_invalid_style_changes_nothing(root, style, error):
    canvas = viewer(root)
    handle = canvas.add_mesh_arrays(triangle())
    obj = canvas.objects[-1]
    before = dict(obj)
    with pytest.raises(error):
        canvas.set_mesh_style(handle, **{'color': '#ff0000', **style})
    assert obj == before


def test_style_refuses_foreign_removed_and_unsupported_requests(root):
    canvas = viewer(root)
    other = viewer(root)
    foreign = other.add_mesh_arrays(triangle())
    with pytest.raises(TypeError):
        canvas.set_mesh_opacity(object(), 0.5)
    with pytest.raises(ValueError):
        canvas.set_mesh_opacity(foreign, 0.5)
    stippled = canvas.add_mesh_arrays(triangle(), stipple='gray50')
    with pytest.raises(NotImplementedError):
        canvas.set_mesh_opacity(stippled, 0.5)
    gone = canvas.add_mesh_arrays(triangle())
    gone.remove()
    with pytest.raises((ValueError, RuntimeError)):
        canvas.set_mesh_opacity(gone, 0.5)


def test_section_box_is_refused_with_a_typed_error(root):
    canvas = viewer(root)
    with pytest.raises(NotImplementedError, match='section box'):
        canvas.set_section_box((0, 0, 0), (1, 1, 1))
    with pytest.raises(NotImplementedError, match='section box'):
        canvas.clear_section_box()
    assert canvas._section_plane is None


def canvas_texts(canvas, tag):
    return [canvas.canvas.itemcget(item, 'text')
            for item in canvas.canvas.find_withtag(tag)
            if canvas.canvas.type(item) == 'text']


def test_callouts_are_laid_out_apart_from_plain_text_and_clipped(root):
    pytest.importorskip('any3dview.callouts')
    canvas = viewer(root)
    canvas.add_text(Point3D(0, 0, 0), 'plain caption')
    canvas.add_text(Point3D(0, 0, 0), 'pinned value', callout=True, callout_key='pin:01')
    canvas.add_text(Point3D(0, 0, 0), 'other pin', callout=True, callout_key='pin:02')
    canvas.redraw()
    assert canvas_texts(canvas, '_tk3d_text') == ['plain caption']
    assert canvas_texts(canvas, '_tk3d_callout') == ['pinned value', 'other pin']
    assert [p.key for p in canvas._callout_placements] == ['pin:01', 'pin:02']
    assert canvas._callout_omitted == 0
    first = len(canvas.canvas.find_withtag('_tk3d_callout'))
    canvas.redraw()
    assert len(canvas.canvas.find_withtag('_tk3d_callout')) == first
    canvas.set_section_plane((1, 0, 0), 1.0)
    canvas.redraw()
    assert canvas_texts(canvas, '_tk3d_callout') == []
    assert canvas._callout_placements == ()


def test_callouts_disappear_when_the_scene_is_cleared(root):
    pytest.importorskip('any3dview.callouts')
    canvas = viewer(root)
    canvas.add_text(Point3D(0, 0, 0), 'pin', callout=True)
    canvas.redraw()
    canvas.clear(keep_canvas=True)
    canvas.redraw()
    assert canvas.canvas.find_withtag('_tk3d_callout') == ()


def test_colour_only_tk_can_draw_is_accepted(root):
    canvas = viewer(root)
    handle = canvas.add_mesh_arrays(triangle())
    before = dict(canvas.objects[-1])
    with pytest.raises(ValueError):
        canvas.set_mesh_style(handle, outline='#+12345', width=2.5)
    assert canvas.objects[-1] == before


def test_opacity_applies_to_a_mesh_whose_faces_are_all_in_chunks(root):
    canvas = viewer(root)
    empty = MeshArrays(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint32))
    handle = canvas.add_mesh_arrays(empty)
    handle.add_chunk('part', triangle(lines=False))
    canvas.set_mesh_opacity(handle, 0.5)
    assert primitives(canvas, handle, 'faces')[0]['opacity'] == 0.5


def test_zero_opacity_is_refused_because_a_stipple_would_still_show(root):
    canvas = viewer(root)
    handle = canvas.add_mesh_arrays(triangle())
    with pytest.raises(NotImplementedError, match='visib'):
        canvas.set_mesh_opacity(handle, 0.0)
    assert canvas.objects[-1]['opacity'] == 1.0


def test_depth_tested_callouts_are_refused(root):
    canvas = viewer(root)
    with pytest.raises(NotImplementedError):
        canvas.add_text(Point3D(0, 0, 0), 'pin', callout=True, draw_overlay=False)
    assert not canvas.objects


def test_callouts_beyond_the_far_plane_are_not_drawn(root):
    pytest.importorskip('any3dview.callouts')
    canvas = viewer(root)
    canvas.add_text(Point3D(0, 0, 0), 'pin', callout=True)
    canvas.redraw()
    assert len(canvas._callout_placements) == 1
    distance = canvas.camera.position - canvas.camera.target
    canvas.camera.far = 0.5 * distance.length()
    canvas.redraw()
    assert canvas._callout_placements == ()


def test_zero_opacity_is_refused_even_when_the_mesh_already_stores_zero(root):
    canvas = viewer(root)
    handle = canvas.add_mesh_arrays(triangle(), opacity=0.0)
    with pytest.raises(NotImplementedError, match='visib'):
        canvas.set_mesh_opacity(handle, 0.0)
